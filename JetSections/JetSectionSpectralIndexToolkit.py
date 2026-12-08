#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JetSectionSpectralIndexToolkit.py
Toolkit for sections spectral index processing
Created by LizWhitehead - Dec 2026
"""

import JetModelling_MapSetup as JMS
import JetSections.JetSectionToolkit as JST
import JetSections.JetSectionFiles as JSF
import JetModelling_Constants as JMC
import JetModelling_MapAnalysis as JMA
import JetRidgeline.RidgelineFiles as RLF
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import copy

def CommonJetSectionsAcrossMultipleMaps():

    """
    Find the set of common sections, which can be applied to all the maps.
    Determination of the flux for all maps within the set of common sections 
    will allow the spectral index to be calculated along the jet.

    Returns
    -----------
    allmaps_section_params1 - 3D array, shape(m,n,12)
                              Array for all maps, for one side of jet, with section points (x,y * 4),
                              distance from source, flux and area for one side of the jet.
                              n: number of sections
                              m: number of maps

    allmaps_section_params2 - 3D array, shape(m,n,12)
                              Array for all maps, for other side of jet, with section points (x,y * 4),
                              distance from source, flux and area for other side of the jet.
                              n: number of sections
                              m: number of maps
    """

    print('Find a set of common jet sections for all maps')

    # Find the source centres (in pixels) for all maps
    src_centres = np.empty((0,2))                                           # Initialise the source centres (x,y) for the maps
    for map_number in range(JMS.map_count):
        r1 = np.loadtxt(RLF.R1 %(JMS.sName, str(map_number+1)), delimiter=' ')
        src_centres = np.vstack((src_centres, r1[0,0:2]))

    # Get the set of common jet sections
    cn_map_number, cn_section_params1, cn_section_params2 = GetCommonJetSections()

    # Find the maximum number of sections that can be used across all maps
    max_1_sections, max_2_sections = FindMaxNumberOfSections(cn_map_number, cn_section_params1, cn_section_params2, src_centres)
    cn_section_params1 = np.array(cn_section_params1[:max_1_sections])
    cn_section_params2 = np.array(cn_section_params2[:max_2_sections])

    lst_allmaps_section_params1 = []                                        # Initialise list of common section parameters for all maps
    lst_allmaps_section_params2 = []
    for dest_map_number in range(0, JMS.map_count):

        # Update the co-ordinates of the common sections to apply to this map
        if dest_map_number != cn_map_number:
            map_section_params1 = UpdateCoordinates(cn_map_number, dest_map_number, src_centres, cn_section_params1)
            map_section_params2 = UpdateCoordinates(cn_map_number, dest_map_number, src_centres, cn_section_params2)
        else:
            map_section_params1 = cn_section_params1                        # Common sections were derived from this map so don't update co-ordinates
            map_section_params2 = cn_section_params2

        # Update the flux and area for this map. Ensure that we only include flux for areas > than the sigma of the background RMS for this map.
        flux_array = JMA.GetCutout(JMS.map_files[dest_map_number], JMS.mCentres[dest_map_number], JMS.sSizes[dest_map_number])
        flux_array = np.ma.filled(np.ma.masked_invalid(flux_array), 0)      # Mask invalid pixels
        map_section_params1 = UpdateFluxForCommonSections(flux_array, dest_map_number, map_section_params1, map_section_params2[0])
        map_section_params2 = UpdateFluxForCommonSections(flux_array, dest_map_number, map_section_params2, map_section_params1[0])

        # Determine the fractional flux error for all sections
        map_section_params1 = AddFluxErrorsForSpectralIndex(dest_map_number, map_section_params1)
        map_section_params2 = AddFluxErrorsForSpectralIndex(dest_map_number, map_section_params2)

        # Save the file of section parameters and plot the sections for this map
        SaveSpectralIndexSectionFiles(JMS.sName, dest_map_number, map_section_params1, map_section_params2)
        PlotSpectralIndexSections(flux_array, JMS.sName, dest_map_number, map_section_params1, map_section_params2)

        lst_allmaps_section_params1.append(map_section_params1)
        lst_allmaps_section_params2.append(map_section_params2)

    allmaps_section_params1 = np.array(lst_allmaps_section_params1)
    allmaps_section_params2 = np.array(lst_allmaps_section_params2)

    return allmaps_section_params1, allmaps_section_params2

#############################################

def AddFluxErrorsForSpectralIndex(map_number, map_section_params):

    """
    Adds the fractional flux error for each section to the section array.

    Parameters
    -----------
    map_number - number of the map for which the flux errors are being added

    map_section_params - 2D array, shape(n,11)
                         Array for one side of the jet, with section points (x/y * 4), 
                         distance from source and computed parameters

    Returns
    -----------
    updated_section_params - 2D array, shape(n,12)
                             Array with added fractional flux error
    """


    # Initialise updated section parameters array
    updated_section_params = np.empty((0,12))

    for [x1,y1, x2,y2, x3,y3, x4,y4, R_section, flux_section, area_section] in map_section_params:

        fluxerr_section = JMS.bgRMSs[map_number] * area_section                 # Flux error is the summed RMS for the section area
        frac_flux_error = fluxerr_section / flux_section                        # Fractional flux error

        updated_section_params = np.vstack((updated_section_params, np.array([x1,y1, x2,y2, x3,y3, x4,y4, R_section, flux_section, area_section, frac_flux_error])))

    return updated_section_params

#############################################

def FindMaxNumberOfSections(cn_map_number, cn_section_params1, cn_section_params2, src_centres):

    """
    Find the maximum number of sections that can be used across all maps

    Parameters
    -----------
    cn_map_number - number of the map used for the common set of sections

    cn_section_params1 - sections parameters of the common sections for one side of the jet
                         2D array, shape(n,11)
                         Array with section points (x,y * 4), distance from source,
                         flux and area for one side of the jet.

    cn_section_params2 - sections parameters of the common sections for the other side of the jet
                         2D array, shape(n,11)
                         Array with section points (x,y * 4), distance from source,
                         flux and area for one side of the jet.

    src_centres - source centres for all maps

    Returns
    -----------
    max_1_sections - maximum number of sections for one side of the jet

    max_2_sections - maximum number of sections for other side of the jet

    """

    # Find the maximum common distance from source across all maps other than the common sections map
    maxR_1_deg = cn_section_params1[-1,8] * JMS.ddels[cn_map_number]; maxR_2_deg = cn_section_params2[-1,8] * JMS.ddels[cn_map_number]
    for map_number in range(0, JMS.map_count):
        if map_number != cn_map_number:
            sp1, sp2 = LoadSectionParamsForMap(map_number)
            R_1_deg = sp1[-1,8] * JMS.ddels[map_number]; R_2_deg = sp2[-1,8] * JMS.ddels[map_number]
            if R_1_deg < maxR_1_deg: maxR_1_deg = R_1_deg
            if R_2_deg < maxR_2_deg: maxR_2_deg = R_2_deg

    # Find the maximum number of sections in the common sections map, which lie within the max common distance (side 1)
    if cn_section_params1[-1,8] * JMS.ddels[cn_map_number] <= maxR_1_deg:
        max_1_sections = np.size(cn_section_params1, 0)
    else:
        for sect in range(2, np.size(cn_section_params1, 0)):
            R_1_deg = cn_section_params1[-sect,8] * JMS.ddels[cn_map_number]
            if R_1_deg <= maxR_1_deg:
                max_1_sections = np.size(cn_section_params1, 0) - sect + 1
                break

    # Find the maximum number of sections in the common sections map, which lie within the max common distance (side 2)
    if cn_section_params2[-1,8] * JMS.ddels[cn_map_number] <= maxR_2_deg:
        max_2_sections = np.size(cn_section_params2, 0)
    else:
        for sect in range(2, np.size(cn_section_params2, 0)):
            R_2_deg = cn_section_params2[-sect,8] * JMS.ddels[cn_map_number]
            if R_2_deg <= maxR_2_deg:
                max_2_sections = np.size(cn_section_params2, 0) - sect + 1
                break

    # Check whether the co-ordinates of the maximum common sections lie within the cutouts for the other maps
    while not AreMaximumSectionCoordsWithinMapCutouts(cn_map_number, cn_section_params1[max_1_sections-1], src_centres):
        max_1_sections -= 1             # Reduce the maximum section by one and check again
    while not AreMaximumSectionCoordsWithinMapCutouts(cn_map_number, cn_section_params2[max_2_sections-1], src_centres):
        max_2_sections -= 1             # Reduce the maximum section by one and check again

    return max_1_sections, max_2_sections

#############################################

def AreMaximumSectionCoordsWithinMapCutouts(cn_map_number, max_cn_section_coords, src_centres):

    """
    Checks whether the co-ordinates of the maximum common sections lie
    within the cutouts for all the other maps.

    Parameters
    -----------
    cn_map_number - common sections map number

    max_cn_section_coords - co-ordinates of the maximum common section

    src_centres - source centres for all maps

    Returns
    -----------
    are_within_cutouts - boolean, true if the maximum common section
                         co-ordinates lie with the cutouts for all other maps
    """
    are_within_cutouts = True

    for map_number in range(0, JMS.map_count):
        if map_number != cn_map_number:
            map_section_coords = UpdateCoordinates(cn_map_number, map_number, src_centres, max_cn_section_coords)

            cutout_size = JMS.sSizes[map_number]
            x_min = 0; x_max = cutout_size[0]; y_min = 0; y_max = cutout_size[1]

            if (x_min <= map_section_coords[0] <= x_max) and (x_min <= map_section_coords[2] <= x_max) and \
               (x_min <= map_section_coords[4] <= x_max):
                   if map_section_coords[6] != -1 and ((map_section_coords[6] < x_min) or (map_section_coords[6] > x_max)):
                       are_within_cutouts = False
                       break
            else:
                are_within_cutouts = False
                break

            if (y_min <= map_section_coords[1] <= y_max) and (y_min <= map_section_coords[3] <= y_max) and \
               (y_min <= map_section_coords[5] <= y_max):
                   if map_section_coords[6] != -1 and ((map_section_coords[7] < y_min) or (map_section_coords[7] > y_max)):
                       are_within_cutouts = False
                       break
            else:
                are_within_cutouts = False
                break

    return are_within_cutouts

#############################################

def GetCommonJetSections():

    """
    Get the section parameters the set of common sections

    Parameters
    -----------
    map_number - number of the map for which to get the section parameters

    Returns
    -----------
    section_params1 - 2D array, shape(n,11)
                      Array with section points (x,y * 4), distance from source,
                      flux and area for one side of the jet.

    section_params2 - 2D array, shape(n,11)
                      Array with section points (x,y * 4), distance from source
                      flux and area for other side of the jet.
    """

    ordered_freqs = (JMS.freqs).argsort()
    cn_map_number = ordered_freqs[0]            # Use the sections from the low frequency map as the common sections

    # Load the section parameters for the common sections
    cn_section_params1, cn_section_params2 = LoadSectionParamsForMap(cn_map_number)

    return cn_map_number, cn_section_params1, cn_section_params2

#############################################

def LoadSectionParamsForMap(map_number):

    """
    Load the section paramters for the specified map number

    Parameters
    -----------
    map_number - number of the map for which to load the section parameters

    Returns
    -----------
    section_params1 - 2D array, shape(n,11)
                      Array with section points (x,y * 4), distance from source,
                      flux and area for one side of the jet.

    section_params2 - 2D array, shape(n,11)
                      Array with section points (x,y * 4), distance from source
                      flux and area for other side of the jet.
    """

    # Load the section parameters for both sides of the this map
    section_params1 = np.loadtxt(JSF.SP1 %(JMS.sName, str(map_number+1)), delimiter=' ')
    section_params2 = np.loadtxt(JSF.SP2 %(JMS.sName, str(map_number+1)), delimiter=' ')

    # Remove the section volume parameter value, as this is not required to compute the spectral index
    section_params1 = np.delete(section_params1, 10, axis=1)
    section_params2 = np.delete(section_params2, 10, axis=1)

    return section_params1, section_params2

#############################################

def UpdateCoordinates(from_map_number, to_map_number, src_centres, from_coords):

    """
    Update distance parameters for one set of co-ordinates

    Parameters
    -----------
    from_map_number - map number from which the co-ordinates are derived

    to_map_number - map number to which the co-ordinates will be applied

    src_centres - source centres for all maps

    from_coords - array of co-ordinates to be updated

    Returns
    -----------
    coords - as input, but with updated values 
    """

    coords = np.copy(from_coords)       # Intialise updated co-ordinates

    # Update the section co-ordinates and distance from source
    if np.size(coords.shape) == 1:
        coords[0] = src_centres[to_map_number,0] + ((coords[0] - src_centres[from_map_number,0]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[2] = src_centres[to_map_number,0] + ((coords[2] - src_centres[from_map_number,0]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[4] = src_centres[to_map_number,0] + ((coords[4] - src_centres[from_map_number,0]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[1] = src_centres[to_map_number,1] + ((coords[1] - src_centres[from_map_number,1]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[3] = src_centres[to_map_number,1] + ((coords[3] - src_centres[from_map_number,1]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[5] = src_centres[to_map_number,1] + ((coords[5] - src_centres[from_map_number,1]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[6] = np.where(coords[6] == -1, coords[6], src_centres[to_map_number,0] + ((coords[6] - src_centres[from_map_number,0]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number]))
        coords[7] = np.where(coords[7] == -1, coords[7], src_centres[to_map_number,1] + ((coords[7] - src_centres[from_map_number,1]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number]))
        coords[8] = coords[8] * JMS.ddels[from_map_number] / JMS.ddels[to_map_number]       # Distance from source
    else:
        coords[:,0] = src_centres[to_map_number,0] + ((coords[:,0] - src_centres[from_map_number,0]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[:,2] = src_centres[to_map_number,0] + ((coords[:,2] - src_centres[from_map_number,0]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[:,4] = src_centres[to_map_number,0] + ((coords[:,4] - src_centres[from_map_number,0]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[:,1] = src_centres[to_map_number,1] + ((coords[:,1] - src_centres[from_map_number,1]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[:,3] = src_centres[to_map_number,1] + ((coords[:,3] - src_centres[from_map_number,1]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[:,5] = src_centres[to_map_number,1] + ((coords[:,5] - src_centres[from_map_number,1]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number])
        coords[:,6] = np.where(coords[:,6] == -1, coords[:,6], src_centres[to_map_number,0] + ((coords[:,6] - src_centres[from_map_number,0]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number]))
        coords[:,7] = np.where(coords[:,7] == -1, coords[:,7], src_centres[to_map_number,1] + ((coords[:,7] - src_centres[from_map_number,1]) * JMS.ddels[from_map_number] / JMS.ddels[to_map_number]))
        coords[:,8] = coords[:,8] * JMS.ddels[from_map_number] / JMS.ddels[to_map_number]       # Distance from source

    return coords

#############################################

def UpdateFluxForCommonSections(flux_array, map_number, section_params, last_coords):

    """
    Update the flux and section area for the set of common sections

    Parameters
    -----------
    flux_array - flux array for the map to which these sections will be applied

    map_number - number of the map being updated

    section_params - group of sections on one side of the jet
                     2D array, shape(n,12)
                     Array with section points (x,y * 4), distance from source,
                     flux, volume and area for one side of the jet

    last_coords - initial value of co-ordinates of the previous section

    Returns
    -----------
    section_params - as input, but with updated flux and area
    """

    # Get the flux and area for the section group
    last_polypoints = last_coords[0:8]
    sect_count = 0
    for [x1,y1, x2,y2, x3,y3, x4,y4, R, old_flux, old_area] in section_params:
        sect_count += 1

        polypoints = np.array([x1,y1, x2,y2, x3,y3, x4,y4])         # Set the current section polygon points
        if sect_count + 1 > np.size(section_params, 0):             # Set the next section polygon points
            next_polypoints = np.full((1,8), np.nan)
        else:
            next_polypoints = section_params[sect_count,0:8]

        # Get the section flux and area
        section_flux, section_area = JST.GetFlux(flux_array, JMS.bgMeans[map_number], polypoints, last_polypoints, next_polypoints)
        section_params[sect_count-1,9] = section_flux
        section_params[sect_count-1,10] = section_area

        last_polypoints = np.array([x1,y1, x2,y2, x3,y3, x4,y4])    # Save the last section polygon points          

    return section_params

#############################################

def SaveSpectralIndexSectionFiles(source_name, map_number, section_parameters1, section_parameters2):

    """
    Saves the edge point and section files for each side of the jet

    Parameters
    -----------
    source_name - str,
                  the name of the source

    map_number - number of the map for files being saved

    section_parameters1 - 2D array, shape(n,12)
                          Array for one side of the jet, with section points (x/y * 4), 
                          distance from source and computed parameters

    section_parameters2 - 2D array, shape(n,12)
                          Array for other side of the jet, with section points (x/y * 4), 
                          distance from source and computed parameters
    """

    fileSI1 = np.column_stack((section_parameters1[:,0], section_parameters1[:,1], section_parameters1[:,2], section_parameters1[:,3], \
                               section_parameters1[:,4], section_parameters1[:,5], section_parameters1[:,6], section_parameters1[:,7], \
                               section_parameters1[:,8], section_parameters1[:,9], section_parameters1[:,10], section_parameters1[:,11]))
    fileSI2 = np.column_stack((section_parameters2[:,0], section_parameters2[:,1], section_parameters2[:,2], section_parameters2[:,3], \
                               section_parameters2[:,4], section_parameters2[:,5], section_parameters2[:,6], section_parameters2[:,7], \
                               section_parameters2[:,8], section_parameters2[:,9], section_parameters2[:,10], section_parameters2[:,11]))
    np.savetxt(JSF.SI1 %(source_name, str(map_number+1)), fileSI1, delimiter=' ', \
               header='section x1-coord (pix), section y1-coord (pix), section x2-coord (pix), section y2-coord (pix), ' + \
                      'section x3-coord (pix), section y3-coord (pix), section x4-coord (pix), section y4-coord (pix), ' + \
                      'section R (pix), section flux (Jy/beam), section area (pix**2), factional flux error')
    np.savetxt(JSF.SI2 %(source_name, str(map_number+1)), fileSI2, delimiter=' ', \
               header='section x1-coord (pix), section y1-coord (pix), section x2-coord (pix), section y2-coord (pix), ' + \
                      'section x3-coord (pix), section y3-coord (pix), section x4-coord (pix), section y4-coord (pix), ' + \
                      'section R (pix), section flux (Jy/beam), section area (pix**2), factional flux error')

#############################################

def PlotSpectralIndexSections(flux_array, source_name, map_number, section_parameters1, section_parameters2):

    """
    Plots the jet sections, common to all maps, on the source.

    Parameters
    -----------
    flux_array - 2D array,
                 raw image array

    source_name - str,
                  the name of the source

    map_number - number of the map being plotted

    section_parameters1 - 2D array, shape(n,12)
                          Array for one side of the jet, with section points (x/y * 4), 
                          distance from source and computed parameters

    section_parameters2 - 2D array, shape(n,12)
                          Array for other side of the jet, with section points (x/y * 4), 
                          distance from source and computed parameters
    """

    ImFraction = JMS.ImFractions[map_number]
    sSize = JMS.sSizes[map_number]
    vmin = JMS.vmins[map_number]; vmax = JMS.vmaxs[map_number]

    # Amplify flux by specified factor
    flux_array_plot = JMC.flux_factor * flux_array.copy()

    palette = plt.cm.cividis
    palette = copy.copy(plt.get_cmap("cividis"))
    palette.with_extremes(bad='k')

    y, x = np.mgrid[slice((0),(flux_array_plot.shape[0]),1), slice((0),(flux_array_plot.shape[1]),1)]
    y = np.ma.masked_array(y, mask=np.ma.masked_invalid(flux_array_plot).mask)
    x = np.ma.masked_array(x, mask=np.ma.masked_invalid(flux_array_plot).mask)

    # Reduce plotted region by specified factor
    x_pixels_not_plotted = (1.0 - ImFraction) * float(sSize[0])
    xplotmin = x_pixels_not_plotted / 2.0
    xplotmax = float(sSize[0]) - (x_pixels_not_plotted / 2.0)
    y_pixels_not_plotted = (1.0 - ImFraction) * float(sSize[1])
    yplotmin = y_pixels_not_plotted / 2.0
    yplotmax = float(sSize[1]) - (y_pixels_not_plotted / 2.0)

    # Plot jet sections
    fig, ax = plt.subplots(figsize=(10,10))
    fig.suptitle('Source: %s' %source_name)
    fig.subplots_adjust(top=0.9)
    ax.set_aspect('equal')
    ax.set_xlim(xplotmin, xplotmax)
    ax.set_ylim(yplotmin, yplotmax)
    
    A = np.ma.array(flux_array_plot, mask=np.ma.masked_invalid(flux_array_plot).mask)
    c = ax.pcolor(x, y, A, cmap=palette, vmin=vmin, vmax=vmax)

    spcount = 0
    for sp in section_parameters1:
        spcount += 1
        x_values = np.array([sp[0], sp[2]])
        y_values = np.array([sp[1], sp[3]])
        ax.plot(x_values, y_values, 'y-', linewidth=0.6)                                # Segment separators
    PlotLastSegment(ax, sp, np.nan)                                                     # Plot last separator

    spcount = 0
    for sp in section_parameters2:
        spcount += 1
        x_values = np.array([sp[0], sp[2]])
        y_values = np.array([sp[1], sp[3]])
        ax.plot(x_values, y_values, 'y-', linewidth=0.6)                                # Segment separators
    PlotLastSegment(ax, sp, np.nan)                                                     # Plot last separator

    # Plot centre line in red, to make it obvious
    sp = section_parameters1[0,:]
    x_values = np.array([sp[0], sp[2]])
    y_values = np.array([sp[1], sp[3]])
    ax.plot(x_values, y_values, 'r-', linewidth=0.8)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    fig.colorbar(c, cax = cax)
    
    fig.savefig(JSF.SIimage %(source_name, str(map_number+1)))
    plt.close(fig)

#############################################

def PlotLastSegment(ax, sp, last_3point_base):

    """
    Plots the edge points and jet sections on the source.

    Parameters
    -----------
    sp - 1D array
         section points (x/y * 4), distance from source 
         and computed parameters for last segment

    ax - plot axes

    last_3point_base - last set of base coordinates, used in the case of a 3-point segment
    """

    # Check if this is a 3-point segment
    if sp[6] == -1:
        if not np.isnan(last_3point_base).any():
            # Plot lines to the 3rd point from the set of edge points that form the last 3-point base
            ax.plot(np.array([last_3point_base[0], sp[4]]), np.array([last_3point_base[1], sp[5]]), 'g-', linewidth=0.6)
            ax.plot(np.array([last_3point_base[2], sp[4]]), np.array([last_3point_base[3], sp[5]]), 'g-', linewidth=0.6)
        else:
            # Plot a small line around the 3rd point, with the same gradient as the last section separator
            grad = (sp[3] - sp[1]) / (sp[2] - sp[0])
            point1_x = sp[4] - 3.0; point1_y = sp[5] - (grad * 3.0)         # 3 pixels change in x on either side of the point
            point2_x = sp[4] + 3.0; point2_y = sp[5] + (grad * 3.0)
            ax.plot(np.array([point1_x, point2_x]), np.array([point1_y, point2_y]), 'g-', linewidth=0.6)
    else:
        ax.plot(np.array([sp[4], sp[6]]), np.array([sp[5], sp[7]]), 'g-', linewidth=0.6)

#############################################