from statsmodels.stats.tests.test_contingency_tables import fname

from bootstrap import *

def get_arctic_ocn_region_mask(regions):
	'''
	Load cell mask for union of Arctic Ocean regions.
	Valid region names
	- Baffin Bay
	- Baltic Sea
	- Barents Sea
	- Canada Basin
	- Canadian Archipelago
	- Central Arctic
	- Chukchi Sea
	- East Siberian Sea
	- Greenland Sea
	- Hudson Bay
	- Irminger Sea
	- Kara Sea
	- Labrador Sea
	- Laptev Sea
	- North Sea
	- Norwegian Sea
	- Beaufort Gyre
	- Beaufort Gyre Shelf
	- Arctic Ocean (no Barents/Kara Seas)

	:param regions: Name of Arctic ocean region(s) [str or lst]
	:return: cell mask
	'''
	regionMaskDir = '/global/cfs/cdirs/m1199/milena/mpas-region_masks/ARRM10to60E2r1_arcticRegions.nc'
	if not isinstance(regions, list):
		regions = [regions]

	dsRegionMask = xr.open_dataset(regionMaskDir)
	all_regions = dsRegionMask.regionNames.values.astype(str)

	cellMask = None
	for reg in regions:
		# print(reg)
		# regionIndex = all_regions.index(reg)
		i = np.argwhere(all_regions == reg)
		dsMask = dsRegionMask.isel(nRegions=int(i))

		if cellMask is not None:
			cellMask = np.logical_or(cellMask, dsMask.regionCellMasks == 1)
		else:
			cellMask = dsMask.regionCellMasks == 1

	return cellMask

def get_nearest_coord_idx(lons, lats, targetcoord):
	'''
	determine the index of the nearest point to a target from an
	unstructured list of coodinate pairs.
	:param lats: iterable of latitudes
	:param lons: iterable of longitudes
	:param targetcoord: [lon, lat]
	:return:  index of  [lon, lat] coordinate pair nearest the target coordinate

	>>> lons = np.linspace(-20, 0, 20)
	>>> lats = np.linspace(30, 80, 20)
	>>> get_nearest_coord_idx(lons, lats, [-19.8, 30.2])
	0
	>>> get_nearest_coord_idx(lons, lats, [-7, 61])
	12
	'''
	coords = np.array([lons, lats]).T
	idx = np.argmin(np.linalg.norm(coords - targetcoord, axis=1))
	return int(idx)

def mpaso_mesh_latlon(mesh=None):
	if mesh is None:
		mesh = xr.open_dataset(MESHFILE_OCN)
	lonCell = mesh.lonCell.values
	latCell = mesh.latCell.values
	lonCell = 180 / np.pi * lonCell
	latCell = 180 / np.pi * latCell
	lonCell[lonCell > 180] -= 360
	return latCell, lonCell, mesh.nCells.values

def mpaso_depth(mesh=None):
	if mesh is None:
		mesh = xr.open_dataset(MESHFILE_OCN)
		mesh.sel(Time=0)
	layer = mesh.layerThickness
	dz = layer.where(layer > 0).mean(dim='nCells', skipna=True).values
	return np.cumsum(dz)

def zip_subset_by_time(dates, getfile, varnames, mask=None, **kwargs):
	v = [VARNAMES[i] for i in varnames]
	d = dates[0]
	subset = getfile(d.year, d.month, **kwargs)[v]

	for d in tqdm(dates[1:], total=len(dates), initial=1):
		data = getfile(d.year, d.month, **kwargs)[v]
		subset = xr.concat([subset, data], dim='Time')

	return subset

def max_mld_ts_dir(runnum='0151'):
	return f'/global/cfs/cdirs/m1199/e3sm-arrm-simulations/E3SM-Arcticv2.1_historical{runnum}/timeseries_data/maxMLD/'

def subset_region_from_ds(region_names, ds):
	if not isinstance(region_names, list):
		region_names = [region_names]

	all_regions = ds.regionNames.data
	idx = []
	for reg in region_names:
		i = np.argwhere(all_regions == reg)
		idx.append(int(i))

	return ds.isel(nRegions=idx)

def get_e3sm_run_path(runname, component):
	if runname == 'control':
		runname = 'E3SMv2.1B60to10rA02'
		path = E3SM_SIM_PATH + runname
	elif runname == 'ssp370_0101':
		runname = 'E3SM-Arcticv2.1_ssp370_0101'
		path = f'/pscratch/sd/d/dcomeau/e3sm_scratch/pm-cpu/{runname}/'
	else:
		runname = f'E3SM-Arcticv2.1_{runname}'
		path = E3SM_SIM_PATH + runname

	path += f'/archive/{component}/hist/'
	return path, runname

def get_control_singlevar_file(varname, component, year, month):
	path = get_e3sm_run_path(runname='control', component=component)[0] + f'../singleVarFiles/{varname}/'
	# todo: edit this for atmo and ice
	meshtype = 'mpaso'
	if varname == 'maxMLD':
		fname = f'dThreshMLD.E3SMv2.1B60to10rA02.mpaso.hist.am.timeSeriesStatsMonthlyMax.{year:04}-{month:02}-01.nc'
	else:
		fname = f'{varname}.E3SMv2.1B60to10rA02.{meshtype}.hist.am.timeSeriesStatsMonthly.{year:04}-{month:02}-01.nc'
	return xr.open_dataset(path+fname)

def get_mpaso_file_by_date(year, month, runname, varname='timeSeriesStatsMonthly'):
	'''
	Open and return the netcdf file containing ocean data for the specified run number
	:param year: year [int]
	:param month: month [int]
	:param runname: run name [string], use 'control' for 400 yr control spin-up
	:param varname: output variable type str
	:return: xarray dataset
	'''
	path, runname = get_e3sm_run_path(runname, 'ocn')
	path += f'{runname}.mpaso.hist.am.{varname}.{year:04}-{month:02}-01.nc'

	if not os.path.exists(path):
		print(path, ' does not exist')
		raise FileNotFoundError
	else:
		f = xr.open_dataset(path)
		return f

def get_mpassi_file_by_date(year, month, runname, varname='timeSeriesStatsMonthly'):
	'''
	Open and return the netcdf file containing sea ice data for the specified run number
	:param year: year [int]
	:param month: month [int]
	:param runname: run name [string], use 'control' for 400 yr control spin-up
	:param varname: output variable type str
	:return: xarray dataset
	'''
	path, runname = get_e3sm_run_path(runname, 'ice')
	path += f'{runname}.mpassi.hist.am.{varname}.{year:04}-{month:02}-01.nc'

	if not os.path.exists(path):
		print(path, ' does not exist')
		raise FileNotFoundError
	else:
		f = xr.open_dataset(path)
		return f

def get_atmo_file_by_date(year, month, runname, timestep='h0'):
	'''
	Open and return the netcdf file containing atmospheric data for the specified run number
	:param year: year [int]
	:param month: month [int]
	:param runname: run name [string], use 'control' for 400 yr control spin-up
	:param timestep: h0 - h4
		h0: monthly averages
		h1: daily averages
		h2: 6-hourly averages
		h3: 6-hourly instantaneous fields
		h4: other 6-hourly instantaneous fields
	:return: xarray dataset
	'''

	path, runname = get_e3sm_run_path(runname, 'atm')
	path += f'{runname}.eam.{timestep}.{year:04}-{month:02}.nc'

	if not os.path.exists(path):
		print(path, ' does not exist')
		raise FileNotFoundError
	else:
		f = xr.open_dataset(path)
		return f

def get_composite_file_by_date(year, month, varname):
	root = '/global/cfs/cdirs/m1199/romina/data/composite_fields/'
	if varname == 'qnet':
		return xr.open_dataset(root + 'netHeatFlux_historical.nc')
	elif varname == 'eke':
		f = f'eke_historical/eke_historical_{year}-{month:02}.nc'
		return xr.open_dataset(root + f)
	else:
		raise NotImplementedError

def get_climatology(varname, month, runtype, overwrite=False):
	fname = '/global/cfs/cdirs/m1199/romina/data/climos/'
	fname += f'{varname}_climo_m{month:02}_{runtype}.nc'

	if os.path.exists(fname) and not overwrite:
		print(f'File exists. Returning {fname}.')
		return xr.open_dataset(fname)

	runnames = ['control']
	yearrange = range(1, 387)

	if runtype == 'historical':
		runnames = ['historical0101', 'historical0151', 'historical0201', 'historical0251', 'historical0301']
		yearrange = range(1950, 2015)

	elif runtype == 'forecast':
		runnames = ['ssp370_0101', 'ssp370_0201']
		yearrange = range(2015, 2097)

	ocn_fields = {
		'maxMLD':'timeMonthlyMax_max_dThreshMLD',
		'filename':'timeSeriesStatsMonthlyMax',
		'sst':'timeMonthly_avg_seaSurfaceTemperature',
	}

	ice_fields = {
		'sic': 'timeMonthly_avg_iceAreaCell',
		'filename': 'timeSeriesStatsMonthly',
		'sia':'timeMonthly_avg_iceAgeCell',
		'siv':'timeMonthly_avg_iceVolumeCell',
		'sssal': 'timeMonthly_avg_seaSurfaceSalinity',
	}

	atm_fields = {
		'slp':'PSL',
		'wind10':'U10',
	}


	ds = {}
	for runname in runnames:
		print(runname)
		times_included = []
		climodat = None

		for year in tqdm(yearrange):
			if varname in ocn_fields:
				vname_long = ocn_fields[varname]
				if runname == 'control' and varname == 'maxMLD':
					fpath = (get_e3sm_run_path(runname, 'ocn')[0] +
							 '../singleVarFiles/maxMLD/'
							 f'dThreshMLD.E3SMv2.1B60to10rA02.mpaso.hist.am.timeSeriesStatsMonthlyMax.{year:04}-{month:02}-01.nc')
					modeldat = xr.open_dataset(fpath)
				else:
					modeldat = get_mpaso_file_by_date(year, month, runname, varname=ocn_fields['filename'])

			elif varname in ice_fields:
				vname_long = ice_fields[varname]
				modeldat = get_mpassi_file_by_date(year, month, runname, varname=ice_fields['filename'])

			elif varname in atm_fields:
				vname_long = atm_fields[varname]
				modeldat = get_atmo_file_by_date(year, month, runname)

			if climodat is None:
				# todo: squeeze Time dimension
				climodat = modeldat[vname_long].rename(varname)
				climodat['runname'] = runname
				if varname in atm_fields:
					climodat['lat'] = modeldat.lat
					climodat['lon'] = modeldat.lon
			else:
				climodat.data += modeldat[vname_long].values

			if 'Time' in modeldat.dims:
				times_included.append(modeldat.Time.values[0])
			else:
				times_included.append(modeldat.time.values[0])



		climodat.data /= len(times_included)

		ds[runname] = climodat

	da = xr.concat(ds.values(), dim='runname')
	ds = xr.Dataset({varname:da})
	ds['dates_included'] = times_included
	ds.to_netcdf(fname)
	return ds

def get_ensemble_average(year, month, component, **kwargs):

	data = []
	ensemble_members = ['0101', '0151', '0201', '0251', '0301']
	for member in ensemble_members:
		if component == 'ocn':
			data.append(get_mpaso_file_by_date(year, month, 'historical'+member, **kwargs))
		elif component == 'ice':
			data.append(get_mpassi_file_by_date(year, month, 'historical'+member, **kwargs))
		elif component == 'atm':
			data.append(get_atmo_file_by_date(year, month, 'historical'+member, **kwargs))

	ds = xr.concat(data, dim='runname')
	return ds

def load_composites(years, months, param, subset={}):

	comp = None
	for y in tqdm(years):
		for m in months:
			x = get_composite_file_by_date(y, m, param)
			if subset != {}:
				x = x.isel(subset)

			if comp is None:
				comp = x
			else:
				comp = xr.concat([comp, x], dim='Time')

	return comp

if __name__ == '__main__':
	pass
	p = get_e3sm_run_path('control', 'ocn')
	print(p)
	# %%
	# get_arctic_ocn_region_mask('Labrador Sea')
	# for i in range(12):
	# 	print(i + 1)
	# 	get_climatology('slp', i+1, 'historical', overwrite=True)
	# # mpaso_mesh_latlon()


	# %%
	# f = xr.open_dataset('/global/cfs/cdirs/m1199/e3sm-arrm-simulations/E3SM-Arcticv2.1_historical0151/archive/ocn/hist/E3SM-Arcticv2.1_historical0151.mpaso.hist.am.timeSeriesStatsMonthlyMax.1960-01-01.nc')
	# print()
	# year = 1950
	# max_mld_file = max_mld_ts_dir() + f'arcticRegions_max_year{year}.nc'
	#
	# max_mld = xr.open_dataset(max_mld_file)
	#
	# roi = subset_region(['Labrador Sea', 'Irminger Sea'], max_mld)
	# print()
	# mesh = xr.open_dataset(MESHFILE_OCN)
	# lons, lats, _ = mpaso_mesh_latlon(mesh)
	# mask = geopolygon_mask('regional_masks/LabSea_whole.geojson', lons, lats)
	# mask = np.argwhere(mask).squeeze()
	#
	# comp = load_composites([1950, 2009, 2013, 1951, 2007], [i + 1 for i in range(12)], 'eke',
	# 				{'nCells':mask, 'runname':[3]})
