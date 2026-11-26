import json

from combine_subset_e3sm import compute_eke
from helpers import *
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from open_e3sm_files import *
import os
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon
import xarray as xr



# from analysis.make_plots import make_scatter_plot
from mpas_analysis.shared.io.utility import get_files_year_month, decode_strings

from plot_unstructured import *

colorIndices = [0, 14, 28, 57, 85, 113, 125, 142, 155, 170, 198, 227, 242, 255]


def open_some_data():
	# Settings for nersc
	meshName = 'ARRM10to60E2r1'
	meshfile = ('/global/cfs/cdirs/e3sm/inputdata/ocn/mpas-o/ARRM10to60E2r1/'
				'mpaso.ARRM10to60E2r1.rstFrom1monthG-chrys.220802.nc')
	runname = 'E3SM-Arcticv2.1_historical0151'
	modeldir = f'/global/cfs/cdirs/m1199/e3sm-arrm-simulations/{runname}/archive'
	regionMaskDir = '/global/cfs/cdirs/m1199/milena/mpas-region_masks/'
	isShortTermArchive = True

	year = 1960
	month = 1

	############ MPAS-Ocean fields
	modelname = 'ocn'
	modelnameOut = 'ocean'
	modelcomp = 'mpaso'

	# mpasFile = 'highFrequencyOutput'
	# mpasFileDayformat = '01_00.00.00'
	# timeIndex = 0
	# variables = [
	# 			{'name': 'temperatureAtSurface',
	# 			 'mpasvarname': 'temperatureAtSurface',
	# 			 'title': 'SST',
	# 			 'units': '$^\circ$C',
	# 			 'factor': 1,
	# 			 'colormap': plt.get_cmap('RdBu_r'),
	# 			 'clevels':   [-1.8, -1.6, -0.5, 0.0, 0.5, 2.0, 4.0, 8.0, 12., 16., 22.],
	# 			 'clevelsNH': [-1.8, -1.6, -1.0, -0.5, 0.0, 0.5, 2.0, 4.0, 6.0, 8.0, 12.],
	# 			 'clevelsSH': [-1.8, -1.6, -1.0, -0.5, 0.0, 0.5, 2.0, 4.0, 6.0, 8.0, 12.],
	# 			 'is3d': False},
	# ]
	dlevels = [0., 50.]  # depth levels

	mpasFile = 'timeSeriesStatsMonthlyMax'
	mpasFileDayformat = '01'
	timeIndex = 0
	variables = [
		{'name': 'maxMLD',
		 'mpasvarname': 'timeMonthlyMax_max_dThreshMLD',
		 'title': 'Maximum MLD',
		 'units': 'm',
		 'factor': 1,
		 'colormap': plt.get_cmap('viridis'),
		 'clevels': [10., 50., 80., 100., 150., 200., 300., 400., 800., 1200., 2000.],
		 'clevelsNH': [50., 100., 150., 200., 300., 500., 800., 1200., 1500., 2000., 3000.],
		 'clevelsSH': [10., 50., 80., 100., 150., 200., 300., 400., 800., 1200., 2000.],
		 'is3d': False}
	]

	# Info about MPAS mesh
	dsMesh = xr.open_dataset(meshfile)
	lonCell = dsMesh.lonCell.values
	latCell = dsMesh.latCell.values
	lonCell = 180 / np.pi * lonCell
	latCell = 180 / np.pi * latCell
	lonEdge = dsMesh.lonEdge.values
	latEdge = dsMesh.latEdge.values
	lonEdge = 180 / np.pi * lonEdge
	latEdge = 180 / np.pi * latEdge
	lonVertex = dsMesh.lonVertex.values
	latVertex = dsMesh.latVertex.values
	lonVertex = 180 / np.pi * lonVertex
	latVertex = 180 / np.pi * latVertex
	depth = dsMesh.bottomDepth
	# Find model levels for each depth level (relevant if plotDepthAvg = False)
	z = dsMesh.refBottomDepth
	zlevels = np.zeros(np.shape(dlevels), dtype=np.int64)
	for id in range(len(dlevels)):
		dz = np.abs(z.values - dlevels[id])
		zlevels[id] = np.argmin(dz)

	modelfile = f'{modeldir}/ocn/hist/{runname}.{modelcomp}.hist.am.{mpasFile}.{year:04d}-{month:02d}-{mpasFileDayformat}.nc'
	print(modelfile)
	# modelfile = f'{modeldir}/{modelcomp}.hist.am.timeSeriesStatsMonthly.{year:04d}-{month:02d}-{mpasFileDayformat}.nc' # old (v1) filename format
	ds = xr.open_dataset(modelfile).isel(Time=timeIndex)

	# groupName = 'arctic_atlantic_budget_regions'
	# regionMaskFile = f'{regionMaskDir}/{meshName}_{groupName}.nc'
	regionMaskFile = f'{regionMaskDir}/ARRM10to60E2r1_arcticRegions.nc'
	if os.path.exists(regionMaskFile):
		dsRegionMask = xr.open_dataset(regionMaskFile)
		allRegions = decode_strings(dsRegionMask.regionNames)

	areaCell = dsMesh.areaCell

	regionIndices = []
	cellMask = None
	regionNames = ['Labrador Sea', 'Irminger Sea']
	for regionName in regionNames:
		print(regionName)
		regionIndex = allRegions.index(regionName)
		# regionIndices.append(regionIndex)

		dsMask = dsRegionMask.isel(nRegions=regionIndex)

		if cellMask is not None:
			cellMask = np.logical_or(cellMask, dsMask.regionCellMasks == 1)
		else:
			cellMask = dsMask.regionCellMasks == 1
	#
	# 	localArea = areaCell.where(cellMask, drop=True)
	# 	regionalArea = localArea.sum()

	# regionIndex = regionNames.index('North Atlantic subpolar gyre')
	# dsMask = dsRegionMask.isel(nRegions=regionIndex)
	# cellMask = dsMask.regionCellMasks == 1

	figtitle = 'Jan 1960'
	dotSize = 0.25
	# make_scatter_plot(lon, lat, dotSize, figtitle, fld=ds['temperatureAtSurface'])

	var = variables[0]
	varname = var['name']
	mpasvarname = var['mpasvarname']
	factor = var['factor']
	clevels = var['clevels']
	clevelsNH = var['clevelsNH']
	clevelsSH = var['clevelsSH']
	colormap = var['colormap']
	vartitle = var['title']
	varunits = var['units']
	fld = ds[mpasvarname]
	cindices = colorIndices

	# # fld = (localArea * fld.where(cellMask, drop=True)).sum(dim='nCells') / regionalArea
	# lon = (cellMask * lonCell).where(cellMask, drop=True)
	# lat = (cellMask * latCell).where(cellMask, drop=True)
	# fld = (cellMask * fld).where(cellMask, drop=True)

	lat = latCell
	lon = lonCell

	print('starting image')
	fig, ax = unstructured_pcolor(lat, lon, fld, landmask=True, dotsize=dotSize, clabel=varunits,
								  extent=[-70, -30, 50, 70],
								  interp=False)
	print('done')

	plt.title(vartitle + ' ' + figtitle)
	plt.show()

def plot_regional_avg_max_mld():
	months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
	ystart = 1950
	yend = 2015  # historical only goes until 2014

	# Get a specific colormap, e.g., 'viridis'
	cmap = cm.get_cmap('viridis')
	# need to normalize because color maps are defined in [0, 1]
	norm = colors.Normalize(ystart, yend)

	for year in range(ystart, yend):
		print(year)
		max_mld_file = max_mld_ts_dir() + f'arcticRegions_max_year{year}.nc'
		max_mld = xr.open_dataset(max_mld_file)
		roi = subset_region_from_ds(['Labrador Sea'], max_mld)
		mld = np.squeeze(roi.maxMLD.data)
		c = cmap(norm(year))
		plt.plot(rotate(months, -3), rotate(mld, -3), c=c, alpha=0.8, lw=1)

	ax = plt.gca()
	ax.invert_yaxis()

	plt.ylabel('Max MLD (m)')
	plt.title('Labrador Sea Max MLD')

	# plot colorbar
	plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)
	plt.show()

def plot_atm_data():
	y = 1960
	m = 1
	runname = 'historical0101'
	root = '/global/cfs/cdirs/m1199/e3sm-arrm-simulations/E3SM-Arcticv2.1_historical0101/archive/atm/hist/'
	file = f'E3SM-Arcticv2.1_{runname}.eam.h0.{y}-{m:02}.nc'
	atm = xr.open_dataset(root + file)

	fig, ax = unstructured_pcolor(atm['lat'].values, atm['lon'].values, atm['PSL'].values,
								  extent=[-100, 0, 30, 80],
								  # extenttype='tight',
								  gridlines=True,
								  interp=True)
	plt.show()

def playing_with_plotly():
	import plotly.graph_objects as go
	fig = go.Figure(data=
	go.Contour(
		z=[[10, 10.625, 12.5, 15.625, 20],
		   [5.625, 6.25, 8.125, 11.25, 15.625],
		   [2.5, 3.125, 5., 8.125, 12.5],
		   [0.625, 1.25, 3.125, 6.25, 10.625],
		   [0, 0.625, 2.5, 5.625, 10]],
		dx=10,
		x0=5,
		dy=10,
		y0=10,
	)
	)

	fig.show()

def plot_qnet_data():
	runtype = 'historical'
	runnum = 'avg'
	qnet_file = f'/global/cfs/cdirs/m1199/romina/data/composite_fields/netHeatFlux_{runtype}.nc'
	qnetds = xr.open_dataset(qnet_file)

	if runnum == 'avg':
		qnetds = qnetds.mean(dim='runname')
	else:
		qnetds = qnetds.sel(runname=runtype + runnum)

	# climo for specific months
	y, m, d = dt64_y_m_d(qnetds.Time.values)
	idx = np.squeeze(np.argwhere((m <= 3) | (m >= 10)))
	qnetds = qnetds.isel(Time=idx)

	#  for full year climo
	qnetds = qnetds.mean(dim='Time')

	lat, lon, cellnum = mpaso_mesh_latlon()

	fig, ax = unstructured_pcolor(lat, lon, qnetds['netHeatFlux'].values,
								  projname='Miller',
								  extent=[-70, -30, 50, 70],
								  clim=[-300, 100],
								  cmap='coolwarm',
								  norm=0,
								  clabel='Net Heat Flux ($W/m^2$)',
								  # extenttype='tight',
								  gridlines=True,
								  # interp='mosaic',
								  title=runtype + runnum + ' Oct-Mar',
								  )

	plt.savefig(f'figs/qnet_climo_oct-mar_{runtype}{runnum}.png')
	plt.show()

def plot_heatmap(runnum):
	runtype = 'historical'
	maskfile = f'/global/cfs/projectdirs/m1199/romina/data/misc/maxMLDmask_{runtype}.nc'

	mask = xr.open_dataset(maskfile)

	if runnum == 'avg':
		mask = mask.mean(dim='runname')
	else:
		mask = mask.sel(runname=runtype + runnum)

	# climo for specific months
	y, m, d = dt64_y_m_d(mask.Time.values)
	idx = np.squeeze(np.argwhere((m <= 3) | (m >= 10)))
	mask = mask.isel(Time=idx)

	#  for full year climo
	mask = mask.mean(dim='Time')

	lat, lon, cellnum = mpaso_mesh_latlon()

	fig, ax = unstructured_pcolor(lat, lon, mask['maxMLDmask'].values,
								  extent=[-70, -30, 50, 70],
								  # clim=[-300, 100],
								  # cmap='coolwarm',
								  # norm=0,
								  clabel='max MLD location frequency',
								  # extenttype='tight',
								  gridlines=True,
								  # interp='mosaic',
								  title=runtype + runnum + ' Oct-Mar',
								  )

	# plt.savefig(f'figs/qnet_climo_oct-mar_{runtype}{runnum}.png')
	plt.show()

def plot_field_by_date(date, field, runnum, percentile=-1, plotargs={}):
	runtype = 'historical'
	filemap = {'composites': ['qnet'],
			   'atm':[],
			   'ice':['sic'],
			   'ocn':['maxMLD', 'bvfml']}

	if field in filemap['composites']:
		if field == 'qnet':
			field = 'netHeatFlux'
			qnet_file = f'/global/cfs/cdirs/m1199/romina/data/composite_fields/netHeatFlux_{runtype}.nc'
			dat = xr.open_dataset(qnet_file)
			lat, lon, cellnum = mpaso_mesh_latlon()
		if runnum == 'avg':
			dat = dat.mean(dim='runname')
		else:
			dat = dat.sel(runname=runtype + runnum)
	elif field in COMPONENTS['atm']:
		dat = get_atmo_file_by_date(date.year, date.month, runtype+runnum)
	elif field in COMPONENTS['ice']:
		dat = get_mpassi_file_by_date(date.year, date.month, runtype+runnum)
	elif field in COMPONENTS['ocn']:
		if 'max' in field:
			dat = get_mpaso_file_by_date(date.year, date.month, runtype + runnum,
										  varname='timeSeriesStatsMonthlyMax')
		else:
			dat = get_mpaso_file_by_date(date.year, date.month, runtype+runnum)

		field = VARNAMES[field]
		lat, lon, cellnum = mpaso_mesh_latlon()
	else:
		print(f'Could not locat {field}')
		return



	fielddata = dat[field].values

	# climo for specific months
	y, m, d = dt64_y_m_d(dat.Time.values)

	dat = dat.isel(Time=(y==date.year) & (m==date.month))

	fig, ax = unstructured_pcolor(lat, lon, fielddata, **plotargs)

	if percentile != -1:
		poly_file = 'regional_masks/LabSea_central.geojson'
		my_json = open(poly_file).read()
		mask = geopolygon_mask(my_json, lon, lat)
		p = np.percentile(fielddata.squeeze()[mask], percentile)
		print(f'{percentile} percentile: {p}')

	return fig, ax

def putz_w_labsea_dcmask():
	maskgeojson = 'regional_masks/LabSeaWhole.geojson'
	lat, lon, ncells = mpaso_mesh_latlon()
	runtype = 'historical'
	runnum = '0101'
	varname = 'maxMLD'
	month = [1, 2, 3]
	ovr_write = False
	if isinstance(month, int):
		climo = get_climatology(varname, month, runtype)
		mstr = f'm{month:02}'
	else:
		climo = get_climatology(varname, month[0], runtype)
		for m in month[1:]:
			climo[varname].data += get_climatology(varname, m, runtype)[varname].data

		climo[varname].data /= len(month)
		mstr = f'{MONTHS[month[0] - 1]}-{MONTHS[month[-1] - 1]}'

	if runnum == 'avg':
		climo = climo.mean(dim='runname')
	else:
		climo = climo.sel(runname=runtype + runnum)

	climo = climo[varname].values.squeeze()

	poly_file = 'regional_masks/LabSea_central.geojson'
	my_json = open(poly_file).read()
	mask = geopolygon_mask(my_json, lon, lat)
	mask = mask & (climo > 1000)

	coords = np.array([lon, lat]).T
	points = coords[mask, :]

	hull = ConvexHull(points)


	print('here')
	poly = Polygon(points[hull.vertices])
	print('poly made')
	# 4. Create a GeoDataFrame
	gdf = gpd.GeoDataFrame(index=[0], crs="EPSG:4326", geometry=[poly])
	print('gdf')
	# with open('regional_masks/model_dczone.geojson', 'w') as file:
	# 	file.write(gdf.to_json())

	fig, ax = unstructured_pcolor(lat, lon, climo,
								  extent=[-70, -30, 50, 70],
								  clim=[100, 3500],
								  title=runtype + runnum + ' Jan-Mar Climatology')
	for simplex in hull.simplices:
		plt.plot(points[simplex, 0], points[simplex, 1], 'r-',
				 transform=ccrs.PlateCarree(),
				 zorder=100)

	plt.savefig('figs/LabSea_DCMask.png')
	plt.show()

def plot_transport_ts(gatename):


	data_root = '/global/cfs/cdirs/m1199/romina/data/timeseries/'
	# fname = data_root + f'flowrate_{gatename}_ts_historical.nc'
	fname = data_root + 'brn_dcmean_ts_historical.nc'
	ds_sal = xr.load_dataset(data_root + f'sal_{gatename}_ts_historical.nc')
	ds_temp = xr.load_dataset(data_root + f'ocntemp_{gatename}_ts_historical.nc')
	ds = ds_sal.merge(ds_temp)

	data = ds.resample(Time="YS").mean()
	# plt.title(f'{ds["description"]} (yearly mean)')


	# data = ds.groupby("Time.month").mean(dim="Time")
	# data = data.assign_coords(month=MONTHS)
	# data = data.rename({'month':'Time'})


	plt.title(f'water properties along {gatename} (yearly mean)')


	# for i in range(len(data['runname'])):
	# 	dat_run = data.isel(runname=i)
	# 	plt.scatter(dat_run['sal'], dat_run['ocntemp'], alpha=0.5, label=dat_run['runname'].values)
	# 	# plt.plot(data['Time'], data['brn'].isel(runname=i),
	# 	# 		 label=data['runname'][i].values, alpha=1)

	dat_run = data.isel(runname=3)
	plt.scatter(dat_run['sal'].T, dat_run['ocntemp'].T,
				c=np.repeat(dat_run['depth'], len(dat_run['Time'])),
				alpha=0.5, label=dat_run['runname'].values)
	plt.colorbar(label='Depth (m)')

	s = np.linspace(31,35.5, 20, endpoint=True)
	t = np.linspace(-1, 6, 20, endpoint=True)
	s, t = np.meshgrid(s, t)
	dens = rho(s, t, 0)
	cs = plt.contour(s, t, dens, colors='k', linestyles='--')
	# Add labels to the contours
	plt.clabel(cs, inline=True, fontsize=10)
	plt.legend()

	plt.xlabel('Salinity (PSU)')
	plt.ylabel('Temperature ($^\circ$C)')

	plt.show()

def plot_eke_composites():
	runname = 'historical0101'
	print(runname)
	runnum = ENSEMBLE.index(runname)
	k = 5
	jfile = open('maxMLD_dcmean_ts_historical_sorted.json')
	mldsorted = json.load(jfile)
	jfile.close()

	# depthlim = [500, 2000]
	depthlim = [0, 50]


	mesh = xr.open_dataset(MESHFILE_OCN)
	lats, lons, ncells = mpaso_mesh_latlon(mesh)
	z = mpaso_depth(mesh)
	mask = geopolygon_mask('regional_masks/LabIrm.geojson', lons, lats)
	lons = lons[mask]
	lats = lats[mask]
	# ncells = np.argwhere(mask).squeeze()

	ncells = ncells[mask]
	print('5')
	print(mldsorted[runname][:k])
	print(mldsorted[runname][-k:])

	yrs_max = mldsorted[runname][-k:]
	yrs_min = mldsorted[runname][:k]
	iz1 = np.argmin(np.abs(z - depthlim[0])).squeeze()
	iz2 = np.argmin(np.abs(z - depthlim[1])).squeeze()

	months = [i + 1 for i in range(0, 3)]
	monthsstr = 'JFM'

	compmin = load_composites(yrs_min, months, 'eke',
							  {'nCells': ncells, 'runname':runnum})

	compmin = compmin.isel(nVertLevels=slice(iz1, iz2))
	compmin = compmin.mean(dim=['Time', 'nVertLevels'], skipna=True)

	compmax = load_composites(yrs_max, months, 'eke',
							  {'nCells':ncells, 'runname':runnum})

	compmax = compmax.isel(nVertLevels=slice(iz1, iz2))
	compmax = compmax.mean(dim=['Time', 'nVertLevels'], skipna=True)

	plotargs = dict(
		# projname='PlateCarree',
		extent=[-65, -35, 50, 70],
		clim=[0, 500],
		cmap='turbo',
		clabel='EKE ($cm^2 / S^2$)',
		# extenttype='tight',
		dotsize=1,
		gridlines=True,
		landmask=True,
		dc_contour=True,
		# title=,
	)

	fig, ax = unstructured_pcolor(lats, lons, compmax['eke'].values*10000, **plotargs)
	plt.title(f'Deepest MLD k={k} {runname} depth={str(depthlim)}')
	# plt.savefig(f'figs/eke_k={k}max_{runname}_{depthlim[0]}-{depthlim[1]}m_{monthsstr}.png')
	plt.show()
	fig, ax = unstructured_pcolor(lats, lons, compmin['eke'].values*10000, **plotargs)
	plt.title(f'Shallowest MLD k={k} {runname} depth={str(depthlim)}')
	# plt.savefig(f'figs/eke_k={k}min_{runname}_{depthlim[0]}-{depthlim[1]}m_{monthsstr}.png')

	plt.show()

	plotargs['cmap'] = 'coolwarm'
	plotargs['clim'] = [-0.002, 0.002]
	fig, ax = unstructured_pcolor(lats, lons, compmax['eke'].values - compmin['eke'].values, **plotargs)
	plt.title(f'Diff MLD k={k} {runname} depth={str(depthlim)}')
	# plt.savefig(f'figs/eke_k={k}diff_{runname}_{depthlim[0]}-{depthlim[1]}m_{monthsstr}.png')
	plt.show()

def mess_with_MLEvelocity():
	datapath = '/global/cfs/cdirs/m1199/romina/data/timeseries/mleflowrate_model_dczone_edges_ts_historical.nc'
	mledat = xr.open_dataset(datapath)
	z = mpaso_depth()
	iz= np.argmin(np.abs(z-50)).squeeze()

	# data = mledat.resample(Time="YS").mean()
	# # plt.title(f'{ds["description"]} (yearly mean)')

	# mlets = mledat.isel(nVertLevels=slice(0, iz)).mean(dim=['nVertLevels', 'nEdges'], skipna=True)
	# for i in range(5):
	# 	plt.plot(mlets['Time'].values, mlets['flowrate'].isel(runname=i),
	# 			 label=ENSEMBLE[i], alpha=0.2)
	# plt.legend()
	# plt.show()

	data = mledat.groupby("Time.month").mean(dim="Time")
	data = data.assign_coords(month=MONTHS)
	data = data.rename({'month':'Time'})

	x = data['edgeLength'].isel(runname=0, Time=0)/1000
	x = np.cumsum(x)
	for i in range(12):
		plt.pcolormesh(x, z, data['flowrate'].isel(Time=i, runname=0).values.T, cmap='coolwarm')
		plt.title(MONTHS[i])
		plt.xlim([0,np.max(x)])
		plt.ylim([0, 500])
		plt.clim([-0.02, 0.02])
		ax = plt.gca()
		ax.invert_yaxis()
		plt.colorbar()
		plt.show()

def plot_eke():
	root = 'regional_masks/'
	fname, poly = 'LabSea_whole', True


	poly_gdf = gpd.read_file(root + fname + ".geojson")
	polygon = poly_gdf.union_all()
	# Create points from mesh cell centers
	mesh = xr.open_dataset(MESHFILE_OCN)
	lat, lon, _ = mpaso_mesh_latlon(mesh)
	z = mpaso_depth(mesh)
	depth = [0,500]

	points = gpd.GeoSeries(
		[Point(x, y) for x, y in zip(lon, lat)],
		crs="EPSG:4326"
	)
	# Boolean mask
	mask = points.within(polygon)
	# Subset mesh cells
	cell_ids = np.where(mask)[0]

	dat = get_mpaso_file_by_date(1950, 1, 'historical0201')
	dat = dat.isel(nCells=cell_ids)
	eke = compute_eke(dat)
	eke_subset = eke.isel(nVertLevels=slice(0, np.argmin(np.abs(z-depth[1])).squeeze())).mean(dim='nVertLevels', skipna=True)
	unstructured_pcolor(lat[mask], lon[mask], eke_subset,
						dotsize=1, clim=[0, 0.1],
						title=f"EKE at depth={depth}m",
						clabel='EKE ($m^2/s^2$)')
	plt.show()

def quick_mld_ts():
	f = '/global/cfs/cdirs/m1199/romina/data/timeseries/maxMLD_model_dczone_ts_control.nc'
	ds = xr.open_dataset(f)
	annual_max = ds['maxMLD'].groupby('Time.year').max(dim='Time')
	plt.plot(annual_max['year'], annual_max)
	ax = plt.gca()
	ax.invert_yaxis()
	plt.show()





if __name__ == '__main__':
	print(3)
	# supported values are ['gtk3agg', 'gtk3cairo', 'gtk4agg', 'gtk4cairo', 'macosx', 'nbagg', 'notebook', 'qtagg',
	# 'qtcairo', 'qt5agg', 'qt5cairo', 'tkagg', 'tkcairo', 'webagg', 'wx', 'wxagg', 'wxcairo', 'agg', 'cairo', 'pdf',
	# 'pgf', 'ps', 'svg', 'template', 'module://backend_interagg', 'inline']
	matplotlib.use('module://backend_interagg')
	# print(matplotlib.get_backend())

	# data = get_mpaso_file_by_date(1950, 1, 'historical0101')

	# putz_w_labsea_dcmask()

	# plot_transport_ts('osnap_west_GS')
	# mess_with_MLEvelocity()

	# unstructured_pcolor(0,0,0)
	# open_some_data()
	# plot_atm_data()
	# for run in ['0101', '0151', '0201', '0251', '0301', 'avg']:
	# 	plot_heatmap(run)

	# plot_qnet_data()

	# plot_field_by_date(dt.datetime(1950,1,1),'ssh', '0101')
	# plt.show()

	# plot_eke_composites()

	quick_mld_ts()

	# plot_eke()

	# %% Make some one-off plots of qnet for weird convection years

	# field = 'qnet'
	# plotargs = dict(
	# 	projname='Miller',
	# 	extent=[-70, -30, 50, 70],
	# 	clim=[-400, 100],
	# 	cmap='coolwarm',
	# 	norm=0,
	# 	clabel='Net Heat Flux ($W/m^2$)',
	# 	# extenttype='tight',
	# 	gridlines=True,
	# 	title=' Oct-Mar',
	# )

	# field = 'maxMLD'
	# plotargs = dict(
	# 	projname='Miller',
	# 	extent=[-70, -30, 50, 70],
	# 	clim=[0, 3000],
	# 	cmap='turbo',
	# 	clabel='Max MLD (m)',
	# 	# extenttype='tight',
	# 	dotsize=1,
	# 	gridlines=True,
	# 	title=' Oct-Mar',
	# )

	# field = 'sic'
	# plotargs = dict(
	# 	projname='Miller',
	# 	extent=[-70, -30, 50, 70],
	# 	clim=[0, 1],
	# 	cmap='turbo',
	# 	clabel='Sea Ice Concentration',
	# 	# extenttype='tight',
	# 	dotsize=1,
	# 	gridlines=True,
	# 	title=' Oct-Mar',
	# )

	# field = 'bvfml'
	# plotargs = dict(
	# 	projname='Miller',
	# 	extent=[-70, -30, 50, 70],
	# 	clim=[0, 5e-5],
	# 	cmap='viridis',
	# 	clabel='Mixel Layer Brunt-Vaisala Freq. ($s^{-2}$)',
	# 	# extenttype='tight',
	# 	dotsize=1,
	# 	gridlines=True,
	# 	title=' Oct-Mar',
	# )

	# field = 'ssh'
	# plotargs = dict(
	# 	projname='Miller',
	# 	extent=[-70, -30, 50, 70],
	# 	clim=[0, -2],
	# 	cmap='viridis',
	# 	clabel='Sea surface height (m)',
	# 	# extenttype='tight',
	# 	dotsize=1,
	# 	gridlines=True,
	# 	title=' Oct-Mar',
	# )
	#
	# '''
	# run 0101
	# 1986, high qnet, deep ml
	# 2012, high qnet, shallow ml -> 1950, 1969 deep ml, similar qnet
	# '''
	#
	# for month in [1,2,3,4]:
	# 	date = dt.datetime(2012, month, 1)
	# 	plotargs['title'] = date.strftime('%b %Y')
	# 	plot_field_by_date(date,
	# 					   field=field,
	# 					   runnum='0101',
	# 					   percentile=99,
	# 					   plotargs=plotargs)
	#
	# 	# plt.savefig(f'figs/qnet_byMonth/qnet_{date.strftime("%Y_%m")}.png')
	# 	plt.show()



	# path = '/global/cfs/projectdirs/m1199/e3sm-arrm-simulations/TL319_r05_ARRM10to60E2r1.JRA-MOSART-Phys/archive/ocn/hist/'
	# fname = 'TL319_r05_ARRM10to60E2r1.JRA-MOSART-Phys.mpaso.hist.am.eddyProductVariables.1991-01-01.nc'
	# dat = xr.open_dataset(path + fname)
