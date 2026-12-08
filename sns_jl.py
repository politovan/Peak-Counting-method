import numpy as np
from numpy import savetxt
import pickle 

from astropy.coordinates import SkyCoord, SpectralCoord
from astropy.time import Time
import astropy.units as u

from sunpy.coordinates.frames import Helioprojective

from irispy.io import read_files as read_sp
import iris_get_xy as ixy 

from sunpy.coordinates.ephemeris import get_body_heliographic_stonyhurst
from sunpy.coordinates.frames import HeliographicStonyhurst, Helioprojective

__version__ = "Sep15_2025"

def get_CTI(string_time, time_array_jd):                #CTI after closest time index 
    T1=Time(string_time, format='isot', scale='utc')
    T1_jd = T1.to_value('jd')
    td_arr = abs(T1_jd-time_array_jd)
    inds = np.where(td_arr == np.min(td_arr))[0]
    tind = inds[0]
    if len(inds) > 1:
        print('WARNING - more corresponding time indeces found, adopting the first element of the array.')
    
    return tind   

def get_sns_coordinates(fpras, spwin, ref_wvl, savecoords=False, all_times=False, **kwargs):
    
    if not isinstance(fpras, str):
        raise ValueError('The routine now works with .fits files instead of IRIS SG objects.')
    
    spec = read_sp(fpras, spectral_windows = spwin)
    sp=spec[spwin][0]
    
    nt = nx = int(sp.dimensions[0].value)
    ny = int(sp.dimensions[1].value)
    nlam = int(sp.dimensions[2].value)
    
    xpos, ypos, midind = ixy.sns_get_xy(fpras, all_times=all_times)

    exposures = sp.exposure_time.value
        
    ras_times=sp.axis_world_coords("time", wcs=sp.extra_coords)[0].isot

    jd_ras_times=sp.axis_world_coords("time", wcs=sp.extra_coords)[0]
    jd_ras_times=jd_ras_times.to_value('jd')
    
    sec_times = []
    
    t0=Time(jd_ras_times[0], format='jd', scale='utc')       

    for it in range(nt):
        tit =   Time(jd_ras_times[it], format='jd', scale='utc')
        dt  =    tit-t0
        sec_times.append(dt.to_value('sec'))
        
    sec_times = np.asarray(sec_times)    

    (wave,) = sp.axis_world_coords("wl")
    wvls=wave.to("angstrom").value

    # wcs_loc = sp.wcs.world_to_pixel(
    #     SpectralCoord(ref_wvl, unit=u.angstrom),
    #     SkyCoord(0 * u.arcsec, 0 * u.arcsec, frame=Helioprojective),
    # )
    iris_frame = Helioprojective(observer=get_body_heliographic_stonyhurst("Earth", (ras_times[0])))
    
    wcs_loc = sp.wcs.world_to_pixel(
        SpectralCoord(ref_wvl, unit=u.angstrom),
        SkyCoord(0 * u.arcsec, 0 * u.arcsec, frame=iris_frame))
    
    line_peak_ind = int(np.round(wcs_loc[0]))

    if savecoords:
        
        coordinates = {
            "nt":nt,
            "ny":ny,
            "nlam":nlam,
            "exposures":exposures,
            "ras_times":ras_times,
            "jd_times":jd_ras_times,
            "sec_times":sec_times,
            "wvls":wvls,
            "line_peak_ind":line_peak_ind,
            "xpos":xpos,
            "ypos":ypos
        }
         
        filepath = kwargs['savepath']
        suffix = kwargs.get('suffix', '')

        if 'suffix' in kwargs: 
            savepath = filepath+suffix+'_Py_coordinates_'+kwargs['ionname']+'_'+kwargs['version']+'.pickle'
        else:
            savepath = filepath+'Py_coordinates_'+kwargs['ionname']+'_'+kwargs['version']+'.pickle'
            
        with open(savepath, 'wb') as handle:
            pickle.dump(coordinates, handle)   
        
    return nt, ny, nlam, exposures, ras_times, jd_ras_times, sec_times, wvls, line_peak_ind, xpos, ypos

