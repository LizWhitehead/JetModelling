#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JetParametersSpectralIndexToolkit.py
Toolkit for computing spectral index along a jet.
Created by LizWhitehead - 08/12/2026
"""

import JetModelling_MapSetup as JMS
import JetModelling_Constants as JMC
import JetModelling_SourceSetup as JSS
import JetParameters.JetParameterFiles as JPF
from matplotlib import pyplot as plt, ticker, axis
import numpy as np
from math import log10

#############################################

def GetSpectralIndexParameters(common_section_params1, common_section_params2):

    """
    Compute the spectral index down the jet.

    Parameters
    -----------

    common_section_params1 - 3D array, shape(m,n,12)
                             Array for all maps, for one side of jet, with section points (x,y * 4),
                             distance from source, flux and area for one side of the jet.
                             n: number of sections
                             m: number of maps

    common_section_params2 - 3D array, shape(m,n,12)
                             Array for all maps, for other side of jet, with section points (x,y * 4),
                             distance from source, flux and area for other side of the jet.
                             n: number of sections
                             m: number of maps

    Returns
    -----------
    """

    print('Compute the spectral index along the jet')

    arcsec_to_kpc = JSS.angScale    # arcsec to kpc conversion (kpc/arcsec)
    
    lst_spectralindex_params1 = []          # Initialise list of spectral index parameters
    lst_spectralindex_params2 = []
    for map_number in range(JMS.map_count):
        section_params1 = np.array(common_section_params1[map_number])
        section_params2 = np.array(common_section_params2[map_number])

        # Initialise spectral index parameter arrays for map
        map_spectralindex_parameters1 = np.empty((0,4)); map_spectralindex_parameters2 = np.empty((0,4))

        for [x1,y1, x2,y2, x3,y3, x4,y4, R_section, flux_section, area_section, frac_flux_error] in section_params1:
            R_section = R_section * JMS.ddels[map_number] * 3600 * arcsec_to_kpc                    # Distance from source in kpc
            flux_section = flux_section / JMS.beamareas[map_number]                                 # Flux in Janskys (rather than Jy/beam)
            area_section = area_section * pow((JMS.ddels[map_number] * 3600 * arcsec_to_kpc), 2)    # Area in kpc squared
            map_spectralindex_parameters1 = np.vstack((map_spectralindex_parameters1, np.array([R_section, flux_section, area_section, frac_flux_error])))

        for [x1,y1, x2,y2, x3,y3, x4,y4, R_section, flux_section, area_section, frac_flux_error] in section_params2:
            R_section = R_section * JMS.ddels[map_number] * 3600 * arcsec_to_kpc                    # Distance from source in kpc
            flux_section = flux_section / JMS.beamareas[map_number]                                 # Flux in Janskys (rather than Jy/beam)
            area_section = area_section * pow((JMS.ddels[map_number] * 3600 * arcsec_to_kpc), 2)    # Area in kpc squared
            map_spectralindex_parameters2 = np.vstack((map_spectralindex_parameters2, np.array([R_section, flux_section, area_section, frac_flux_error])))

        PlotSpectralIndexSurfaceBrightness(map_number, map_spectralindex_parameters1, map_spectralindex_parameters2)
        SaveSpectralIndexFilesForMap(map_number, map_spectralindex_parameters1, map_spectralindex_parameters2)

        lst_spectralindex_params1.append(map_spectralindex_parameters1)
        lst_spectralindex_params2.append(map_spectralindex_parameters2)

    spectralindex_parameters1 = np.array(lst_spectralindex_params1)                                 # Spectral index data for all maps (side 1)
    spectralindex_parameters2 = np.array(lst_spectralindex_params2)                                 # Spectral index data for all maps (side 2)

    SaveSpectralIndexDataForSide(JPF.JP_spindex_data_side1, spectralindex_parameters1)
    SaveSpectralIndexDataForSide(JPF.JP_spindex_data_side2, spectralindex_parameters2)

    CalculateAndPlotSpectralIndexForSide(1, spectralindex_parameters1)
    CalculateAndPlotSpectralIndexForSide(2, spectralindex_parameters2)

#############################################

def PlotSpectralIndexSurfaceBrightness(map_number, spectralindex_params1, spectralindex_params2):

    """
    Plots surface brightness data for both sides of the jet.

    Parameters
    -----------
    map_number - number for the map being plotted

    spectralindex_params1 - 2D array, shape(n,3)
                            Array for one side of the jet, with distance from source, flux and area 

    spectralindex_params2 - 2D array, shape(n,3)
                            Array for other side of the jet, with distance from source, flux and area 

    Returns
    -----------
    """

    plot_data_R1 = spectralindex_params1[:,0]; plot_data_R2 = spectralindex_params2[:,0]
    plot_data_avgFlux1 = spectralindex_params1[:,1] / spectralindex_params1[:,2]
    plot_data_avgFlux2 = spectralindex_params2[:,1] / spectralindex_params2[:,2]

    fa_min = min(np.min(plot_data_avgFlux1), np.min(plot_data_avgFlux2))
    fa_max = max(np.max(plot_data_avgFlux1), np.max(plot_data_avgFlux2))
    d_min = min(np.min(plot_data_R1), np.min(plot_data_R2))
    d_max = max(np.max(plot_data_R1), np.max(plot_data_R2))

    fig, ax = plt.subplots()
    fig.suptitle(JMS.sName)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(d_min, d_max)
    ax.set_ylim(fa_min, fa_max)
    axis.Axis.set_major_formatter(ax.xaxis, ticker.ScalarFormatter())

    ax.set_ylabel('Surface Brightness (Jy/kpc2)')
    ax.set_xlabel('Distance (kpc)')

    ax.plot(plot_data_R1, plot_data_avgFlux1, 'r-', label='Flux (N)', marker='.')
    ax.plot(plot_data_R2, plot_data_avgFlux2, 'g-', label='Flux (S)', marker='.')

    ax.legend()

    plt.savefig(JPF.JP_spindex_fluxarea_plot %(JMS.sName, str(map_number+1)))
    plt.close(fig)

#############################################

def SaveSpectralIndexFilesForMap(map_number, spectralindex_params1, spectralindex_params2):

    """
    Saves the spectral index files for both sides of the jet.

    Parameters
    -----------
    map_number - map number for the data being saved

    spectralindex_params1 - 2D array, shape(n,3)
                            Array for one side of the jet, with distance from source, flux, area and fractional flux error

    spectralindex_params2 - 2D array, shape(n,3)
                            Array for other side of the jet, with distance from source, flux, area and fractional flux error 

    Returns
    -----------
    """

    np.savetxt(JPF.JP_spindex_fluxarea_side1 %(JMS.sName, str(map_number+1)), spectralindex_params1, delimiter=' ',
               header='section R (kpc), section flux (Jy), section area (kpc**2), fractional flux error')
    np.savetxt(JPF.JP_spindex_fluxarea_side2 %(JMS.sName, str(map_number+1)), spectralindex_params2, delimiter=' ',
               header='section R (kpc), section flux (Jy), section area (kpc**2), fractional flux error')

#############################################

def SaveSpectralIndexDataForSide(filename, spectralindex_params):

    """
    Saves the spectral index data for one side of the jet in all maps.

    Parameters
    -----------
    filename - name of output file

    spectralindex_params - 3D array, shape(m,n,4)
                           Array for all maps, for one side of the jet, with distance from source, flux, area and fractional flux error.
                           n: number of sections
                           m: number of maps

    Returns
    -----------
    """

    ordered_freqs = (JMS.freqs).argsort()                                                       # Order output by frequency

    # Construct output data
    sp_data = np.empty((0, (JMS.map_count * 5) + 3))                                            # Initialise the output array
    sect_count = np.size(spectralindex_params, 1)                                               # Section count
    for sect_num in range(sect_count):
        line = np.array([spectralindex_params[0,sect_num,0]])                                   # Distance from source (kpc)
        spindex_data = np.empty((0,3))                                                          # Data for calculation of section spectral index
        for map_number in ordered_freqs:
            section_area = spectralindex_params[map_number,sect_num,2]                          # Section area
            section_flux = spectralindex_params[map_number,sect_num,1] / section_area           # Flux (Jy/kpc squared)
            frac_flux_error = spectralindex_params[map_number,sect_num,3]                       # Fractional flux error

            freq = JMS.freqs[map_number] / 1e6                                                  # Freq (MHz)
            log_freq = log10(freq)                                                              # Log freq
            log_section_flux = log10(section_flux)                                              # Log flux
            logflux_err = (1.0 / np.log(10)) * frac_flux_error                                  # Error in log flux

            flux_for_freq = np.array([freq, log_freq, section_flux,                             # All freq and flux data for this map section
                                      log_section_flux, logflux_err])
            logfreq_logflux = np.array([log_freq,log_section_flux,logflux_err])                 # Freq and flux log values for this map section
            
            line = np.hstack((line, flux_for_freq))
            spindex_data = np.vstack((spindex_data, logfreq_logflux))

        logfreq = spindex_data[:,0]; logflux = spindex_data[:,1]; logflux_err = spindex_data[:,2]
        grad_intercept, cov = np.polyfit(logfreq, logflux, 1, w=(1.0 / logflux_err), cov=True)
        gradient = grad_intercept[0]; std_dev = np.sqrt(cov[0][0])
        spindex = - gradient                                                                    # Spectral index for single section

        line = np.hstack((line, spindex, std_dev))
        sp_data = np.vstack((sp_data, line))

    # Header
    header_text = "section R (kpc)"
    for map_number in range(JMS.map_count): header_text += ", freq(MHz), log freq, flux (Jy), log flux, error in log flux"
    header_text += ", spectral index, std deviation"

    np.savetxt(filename %(JMS.sName), sp_data, delimiter=' ', header=header_text)

#############################################

def CalculateAndPlotSpectralIndexForSide(side_number, spectralindex_params):

    """
    Divide the jet into lengths, for which to find the spectral index. 
    Plot log flux vs log freq and determine the spectral index for each of these lengths.

    Parameters
    -----------
    side_number - number of the jet side being processed

    spectralindex_params - 3D array, shape(m,n,4)
                           Array for all maps, for one side of the jet, with distance from source, flux, area and fractional flux error.
                           n: number of sections
                           m: number of maps

    Returns
    -----------
    """

    SPINDEX_INNER_JET_LENGTH = 10                               # Length of the inner jet to ignore in spectral index calculation (kpc)

    # Initialise output file names
    if side_number == 1:
        calculated_spindex_filename = JPF.JP_spectralindex_side1
        spindex_data_plot_filename = JPF.JP_spectralindex_plot_side1
    else:
        calculated_spindex_filename = JPF.JP_spectralindex_side2
        spindex_data_plot_filename = JPF.JP_spectralindex_plot_side2

    section_Rs = np.array(spectralindex_params[0,:,0])          # Distance from source for all jet sections (kpc)

    # Find the first section which has R greater than the inner jet length
    for sect_num in range(np.size(section_Rs)):
        if section_Rs[sect_num] >= SPINDEX_INNER_JET_LENGTH:
            sect_first = sect_num
            R_start = section_Rs[sect_num]
            sect_start = sect_first
            break

    # Divide the jet into lengths, to find the spectral index
    length_spindex_data = np.empty((0,3))                                                       # Initialise spectral index data for jet length
    calc_spindex_data = np.empty((0,4))                                                         # Initialise calculated spectral index data
    for sect_num in range(sect_first, np.size(section_Rs)):
        sect_spindex_data = np.empty((0,3))                                                     # Initialise spectral index data for jet section

        for map_number in range(JMS.map_count):
            section_area = spectralindex_params[map_number,sect_num,2]                          # Section area
            section_flux = spectralindex_params[map_number,sect_num,1] / section_area           # Flux (Jy/kpc squared)
            frac_flux_error = spectralindex_params[map_number,sect_num,3]                       # Fractional flux error

            freq = JMS.freqs[map_number] / 1e6                                                  # Freq (MHz)
            log_freq = log10(freq)                                                              # Log freq
            log_section_flux = log10(section_flux)                                              # Log flux
            logflux_err = (1.0 / np.log(10)) * frac_flux_error                                  # Error in log flux

            logfreq_logflux = np.array([log_freq,log_section_flux,logflux_err])                 # Freq and flux log values for this map section
            sect_spindex_data = np.vstack((sect_spindex_data, logfreq_logflux))

        if (sect_num - sect_start) < JMC.spindex_sections_in_length or sect_num == (np.size(section_Rs) - 1):
            length_spindex_data = np.vstack((length_spindex_data, sect_spindex_data))

            if sect_num == np.size(section_Rs) - 1:                                             # Check whether we've reached the end of the jet
                R_end = section_Rs[sect_num]
                logfreq = length_spindex_data[:,0]; logflux = length_spindex_data[:,1]; logflux_err = length_spindex_data[:,2]
                grad_intercept, cov = np.polyfit(logfreq, logflux, 1, w=(1.0 / logflux_err), cov=True)
                gradient = grad_intercept[0]; intercept = grad_intercept[1]; std_dev = np.sqrt(cov[0][0])
                spindex = - gradient                                                            # Spectral index for this length of the jet

                PlotSpectralIndexData(spindex_data_plot_filename, spindex, std_dev, logfreq, logflux, logflux_err, gradient, intercept, R_start, R_end)
                calc_spindex_data = np.vstack((calc_spindex_data, np.array([R_start, R_end, spindex, std_dev])))
        else:
            R_end = section_Rs[sect_num]
            logfreq = length_spindex_data[:,0]; logflux = length_spindex_data[:,1]; logflux_err = length_spindex_data[:,2]
            grad_intercept, cov = np.polyfit(logfreq, logflux, 1, w=(1.0 / logflux_err), cov=True)
            gradient = grad_intercept[0]; intercept = grad_intercept[1]; std_dev = np.sqrt(cov[0][0])
            spindex = - gradient                                                                # Spectral index for this length of the jet

            PlotSpectralIndexData(spindex_data_plot_filename, spindex, std_dev, logfreq, logflux, logflux_err, gradient, intercept, R_start, R_end)
            calc_spindex_data = np.vstack((calc_spindex_data, np.array([R_start, R_end, spindex, std_dev])))

            length_spindex_data = sect_spindex_data                                             # Re-initialise spectral index data for jet length
            R_start = section_Rs[sect_num]
            sect_start = sect_num

    # Save the calculated spectral indices for the jet lengths
    np.savetxt(calculated_spindex_filename %(JMS.sName), calc_spindex_data, delimiter=' ', header='R_start(kpc), R_end(kpc), spectral index, std deviation')

#############################################

def PlotSpectralIndexData(plot_filename, spectral_index, std_dev, logfreq, logflux, logflux_err, gradient, intercept, R_start, R_end):

    """
    Plot the spectral index data - log flux density vs log frequency.

    Parameters
    -----------
    plot_filename - name of the output plot file

    spectral_index - spectral index value

    std_dev - spectral index value standard deviation

    logfreq - log frequency (x) values

    logflux - log flux density (y) values

    logflux_err - errors in log flux density

    gradient, intercept - gradient, intercept of best fit straight line

    R_start, R_end - start and end distances from source for this jet length

    Returns
    -----------
    """

    fig, ax = plt.subplots()
    fig.suptitle(JMS.sName + ' Spectral Index (' + format(R_start, ".1f") + ' to ' + format(R_end, ".1f") + ' kpc)')

    # Plot the data points
    ax.errorbar(logfreq, logflux, yerr=logflux_err, fmt='o', markersize=4, capsize=4, c='black')
    ax.text(0.95, 0.95, 'Spectral index = ' + format(spectral_index, ".2f") + ' +/- ' + format(std_dev, ".2f"), horizontalalignment='right', verticalalignment='top', transform=ax.transAxes)

    # Plot the best fit straight line
    min_x = np.floor(np.min(logfreq) * 2) / 2; max_x = np.ceil(np.max(logfreq) * 2) / 2
    x = np.linspace(min_x, max_x, 10)
    ax.plot(x, (gradient * x) + intercept, c='red')

    ax.set_xlabel('log frequency (MHz)')
    ax.set_ylabel('log flux density (Jy/kpc2)')

    plt.savefig(plot_filename %(JMS.sName, format(R_start, ".1f"), format(R_end, ".1f")))

    plt.close()
