"""
run_projections.py
Land-ice sea-level projections from FaIR temperatures with the trained
three-layer CVAE models (Antarctica, Greenland, glaciers), 2015-2100.

Examples
  python run_projections.py --ice all --climate facts2_fair_inputs/ssp585/climate.nc --scenario ssp585
  python run_projections.py --ice AIS --gsat gsat.nc --oceantemp ocean_temp.nc --scenario ssp245
  python run_projections.py --ice GIS --regions ALL,no,ne,se,sw,cw,nw --climate ... --scenario ssp126
  python run_projections.py --ice all --climate ... --scenario ssp585 --all-ssps facts2_fair_inputs

Inputs (FACTS2 fair2-climate outputs, degC vs 1850-1900, 19-yr smoothed):
  --climate climate.nc            (group = scenario; surface_temperature, deep_ocean_temperature)
  or --gsat gsat.nc [--oceantemp ocean_temp.nc]
  T1 = surface temperature, T2/T3 = deep-ocean layers 1 and 2. Without deep-ocean
  temperatures (or a FaIR v1 file with one deep layer) the models run on T1 only.

Models (models/<ice>/cvae3_<region>_2100_<variant>.pt):
  default variant: AIS and GIS 3layer_cal (T1+T2+T3), GLA t1only_cal (GSAT only)
  override with --variant 3layer_cal | t1only_cal

Outputs (--out, default projections/):
  <scenario>_<region>_globalsl.nc for each region, plus totals AIS (WAIS+EAIS+PEN),
  GLA (19 regions) and, with --ice all, LANDICE (AIS + GIS + GLA), summed sample by sample.
  Variable sea_level_change (samples, years, locations), mm relative to 2015,
  one trajectory per FaIR sample (FACTS format).
"""
import argparse, os, sys
import numpy as np, torch, xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cvae_3layer as C

ICE = {
    'AIS': dict(regions=['WAIS', 'EAIS', 'PEN'], total='AIS', variant='3layer_cal', tag=lambda r: r),
    'GIS': dict(regions=['ALL'], total=None, variant='3layer_cal', tag=lambda r: f'GIS_{r}'),
    'GLA': dict(regions=[f'RGI{i:02d}' for i in range(1, 20)], total='GLA', variant='t1only_cal', tag=lambda r: r),
}
# maximum regional glacier contribution (mm SLE), Farinotti et al. 2019, as emulandice2 get_glacier_cap
GLACIER_CAP_MM = {'RGI01': 43.3, 'RGI02': 2.6, 'RGI03': 64.8, 'RGI04': 20.5, 'RGI05': 33.6, 'RGI06': 9.1,
                  'RGI07': 17.3, 'RGI08': 0.7, 'RGI09': 32.0, 'RGI10': 0.3, 'RGI11': 0.3, 'RGI12': 0.2,
                  'RGI13': 7.9, 'RGI14': 6.9, 'RGI15': 2.1, 'RGI16': 0.2, 'RGI17': 12.8, 'RGI18': 0.2,
                  'RGI19': 69.4}


# ---------------------------------------------------------------- model
def load_model(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = C.ThreeLayerCVAE(ck['region_name'], temp_dim=ck['temp_dim'], slr_dim=ck['slr_dim'],
                         latent_dim=ck['latent_dim'], hidden_dim=ck['hidden_dim'],
                         n_layers=ck['n_layers'], cond_dim=ck['cond_dim'],
                         deep_features=ck['deep_features'], keep_raw_t1=ck['keep_raw_t1'],
                         param_dim=ck['param_dim'], conditional_prior=ck['conditional_prior'],
                         physics_in_cm=ck['physics_in_cm'])
    m.load_state_dict(ck['model_state_dict']); m.eval()
    return m, ck


def predict(m, T, mask, n_samples=1):
    """T: (B, 3, years) degC; mask: (B, 3). Returns (n_samples, B, years), cm relative to 2015."""
    with torch.no_grad():
        g = m.generate(torch.tensor(T, dtype=torch.float32), n_samples=n_samples,
                       mask=torch.tensor(mask, dtype=torch.float32)).numpy()
    return g * m.slr_scale.numpy() + m.slr_mean.numpy()


# ---------------------------------------------------------------- FaIR input
def read_fair(years, climate=None, scenario=None, gsat=None, oceantemp=None, t1_only=False):
    """Returns T (samples, 3, years) degC and mask (samples, 3)."""
    t2 = t3 = None
    if climate:
        import netCDF4
        groups = list(netCDF4.Dataset(climate).groups)
        grp = scenario if scenario in groups else (groups[0] if groups else None)
        d = xr.open_dataset(climate, group=grp) if grp else xr.open_dataset(climate)
        g = d.surface_temperature.sel(years=years).transpose('samples', 'years').values
        deep = d.deep_ocean_temperature.sel(years=years).transpose('samples', 'years', 'layers')
    else:
        g = xr.open_dataset(gsat).surface_temperature.isel(locations=0).sel(years=years) \
            .transpose('samples', 'years').values
        deep = None
        if oceantemp:
            deep = xr.open_dataset(oceantemp).deep_ocean_temperature.isel(locations=0).sel(years=years) \
                .transpose('samples', 'years', 'layers')
    if deep is not None and deep.sizes['layers'] >= 2:       # FaIR v1 has one deep layer only
        t2, t3 = deep.isel(layers=0).values, deep.isel(layers=1).values
    if t2 is not None and not t1_only:
        return np.stack([g, t2, t3], 1).astype(np.float32), np.ones((len(g), 3), np.float32)
    mask = np.zeros((len(g), 3), np.float32); mask[:, 0] = 1
    return np.stack([g, np.zeros_like(g), np.zeros_like(g)], 1).astype(np.float32), mask


# ---------------------------------------------------------------- output
def write(path, x_cm, years, name, scenario, inputs):
    ds = xr.Dataset(
        dict(sea_level_change=(('samples', 'years', 'locations'), (x_cm * 10.0)[..., None].astype(np.float32)),
             lat=(('locations',), [np.inf]), lon=(('locations',), [np.inf])),
        coords=dict(samples=np.arange(x_cm.shape[0]), years=years, locations=[-1]),
        attrs=dict(description=f'CVAE land-ice projection: {name}', scenario=scenario, inputs=inputs,
                   units='mm', baseyear=2015, source='three-layer CVAE trained on PROTECT (calibrated)'))
    ds.sea_level_change.attrs['units'] = 'mm'
    ds.to_netcdf(path)


def summary(label, x, years):
    q = np.percentile(x[:, -1], [5, 50, 95])
    return f'{label:10s} {years[-1]}: {q[1]:6.2f} cm  [{q[0]:6.2f}, {q[2]:6.2f}]'


def run(args, scenario, climate, gsat, oceantemp):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ices = list(ICE) if args.ice == 'all' else [args.ice]
    grand, years = None, None
    for ice in ices:
        cfg = ICE[ice]
        regions = args.regions.split(',') if args.regions and args.ice != 'all' else cfg['regions']
        variant = args.variant or cfg['variant']
        total = None
        for r in regions:
            path = os.path.join(args.models, ice, f'cvae3_{cfg["tag"](r)}_2100_{variant}.pt')
            m, ck = load_model(path)
            years = ck['years']
            T, mask = read_fair(years, climate, scenario, gsat, oceantemp, t1_only=variant.startswith('t1only'))
            inputs = 'T1+T2+T3' if mask[0, 1] > 0 else 'T1 only'
            x = predict(m, T, mask)[0]
            if ice == 'GLA' and not args.no_cap:
                x = np.minimum(x, GLACIER_CAP_MM[r] / 10.0)
            name = cfg['tag'](r)
            write(os.path.join(args.out, f'{scenario}_{name}_globalsl.nc'), x, years, name, scenario, inputs)
            print(summary(name, x, years) + f'  ({inputs})', flush=True)
            total = x if total is None else total + x
        if cfg['total'] and len(regions) > 1:
            write(os.path.join(args.out, f'{scenario}_{cfg["total"]}_globalsl.nc'), total, years, cfg['total'],
                  scenario, variant)
            print(summary(cfg['total'], total, years))
        if ice == 'GIS':
            total = total if regions == ['ALL'] else None      # basins are part of ALL: not added again
        if total is not None:
            grand = total if grand is None else grand + total
    if args.ice == 'all' and grand is not None:
        write(os.path.join(args.out, f'{scenario}_LANDICE_globalsl.nc'), grand, years, 'LANDICE', scenario, 'mixed')
        print(summary('LANDICE', grand, years))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--ice', default='all', choices=['all', 'AIS', 'GIS', 'GLA'])
    a.add_argument('--regions', default='', help='comma-separated regions (single ice source only)')
    a.add_argument('--variant', default='', help='3layer_cal or t1only_cal (default: per ice source)')
    a.add_argument('--climate', default=None, help='FACTS2 climate.nc')
    a.add_argument('--gsat', default=None, help='FACTS2 gsat.nc')
    a.add_argument('--oceantemp', default=None, help='FACTS2 ocean_temp.nc')
    a.add_argument('--scenario', default='unknown')
    a.add_argument('--all-ssps', default='', help='folder with <ssp>/climate.nc: run every SSP found there')
    a.add_argument('--models', default=os.path.join(HERE, 'models'))
    a.add_argument('--out', default=os.path.join(HERE, 'projections'))
    a.add_argument('--no-cap', action='store_true', help='do not cap glacier regions at their volume')
    a.add_argument('--seed', type=int, default=1234)
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.all_ssps:
        for ssp in sorted(os.listdir(args.all_ssps)):
            f = os.path.join(args.all_ssps, ssp, 'climate.nc')
            if os.path.exists(f):
                print(f'--- {ssp}')
                run(args, ssp, f, None, None)
    else:
        if not (args.climate or args.gsat):
            a.error('give --climate, --gsat (with optional --oceantemp) or --all-ssps')
        run(args, args.scenario, args.climate, args.gsat, args.oceantemp)
