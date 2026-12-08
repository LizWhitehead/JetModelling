#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JetModelling_MapSetup.py
Map-specific parameters for all maps in this run (same AGN, different frequencies)
Created by LizWhitehead - 18/04/2025
"""

from astropy.units import R
import numpy as np
from math import nan

###########################################################################################################
# Parameters for all maps for this source
###########################################################################################################
map_count = 10                  # count of map files in this run
sName = '3C31'                  # Source name
nSig = 4.0                      # The sigma of the RMS flux threshold value

###########################################################################################################
# Set these parameters from the map FITS file
###########################################################################################################
map_files =  np.array(['C:/Maps/3C31.HGEOM2.FITS',                                                                  # FITS map file
                       'C:/Maps/3C31_VLA_360MHz_9arcs.fits',
                       'C:/Maps/3C31_GMRT_615MHz_5arcs.fits',
                       'C:/Maps/3C31_LOFAR_HBA_145MHz_16arcs.fits',
                       'C:/Maps/3C31_LOFAR_LBA_52MHz_52arcs.fits',
                       'C:/Maps/3C31_LOFAR_HBA_145MHz_49arcs.fits',
                       'C:/Maps/3C31_LBA_52MHz_38arcs.fits',
                       'C:/Maps/3C31_VLA_360MHz_14arcs.fits',
                       'C:/Maps/3C31_VLA_360MHz_44arcs.fits',
                       'C:/Maps/3C31-BC-IM.FITS'])
sSizes    =  np.array([np.array([586,815]), np.array([510,900]), np.array([520,1000]),                              # Source size in pixels (x,y sides of containing rectangle, centred on mCentre) 
                       np.array([300,500]), np.array([400,600]), np.array([300,500]),
                       np.array([400,600]), np.array([510,900]), np.array([510,900]), np.array([240,700])])
rmSources =  np.array([np.array([[798,860,10],[952,1090,8],[894,732,15],[764,735,16],[761,780,12],[1038,1098,12]]), # Data to remove bright stars (centre x, centre y, +/- no. of pixels); array of -1's if none
                       np.array([[2075,2161,9],[1918,1847,20],[1922,1889,12],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]]),
                       np.array([[1538,1668,10],[1516,1884,15],[1402,1756,15],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]]),
                       np.array([[932,689,6],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]]),
                       np.array([[932,689,6],[887,1023,10],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]]),
                       np.array([[931,688,8],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]]),
                       np.array([[932,689,6],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]]),
                       np.array([[2056,2082,2],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]]),
                       np.array([[2039,2174,10],[2169,2233,10],[2083,1842,10],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]]),
                       np.array([[2037,2174,4],[2081,1840,4],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1],[-1,-1,-1]])])
bgRMSs_manual =  np.array([0.00020, 0.00028, 0.00038, 0.00044, 0.0060, 0.0051, 0.0030, 0.00020, 0.00025, 0.0010])   # Background RMS and mean flux values read manually from the map (empty arrays if not present)
bgMeans_manual = np.array([0.00014, 0.000068, -0.00016, -0.000091, 0.0018, -0.0000060, 0.00030, -0.0000098, 0.00018, -0.0000086])

###########################################################################################################
# Parameters populated automatically from the FITS file header
###########################################################################################################
rdels = np.empty(map_count); ddels = np.empty(map_count)
beamsizes =  np.empty(map_count); beamareas = np.empty(map_count)
sRAs = np.empty(map_count); sDecs = np.empty(map_count)
bgRMSs = np.empty(map_count); bgMeans = np.empty(map_count)
freqs = np.empty(map_count)
mCentres = np.empty((map_count,2))

###########################################################################################################
# Parameters used for from-data ridgelines.
###########################################################################################################
ridgelines_from_data_side1s = np.array(['C:/JetModelling_FromData/3C31_1.6GHz_ridge_coords1.txt',                   # Input ridgeline data file for side1
                                        'C:/JetModelling_FromData/3C31_360MHz_9_ridge_coords1.txt',
                                        'C:/JetModelling_FromData/3C31_615MHz_ridge_coords1.txt',
                                        'C:/JetModelling_FromData/3C31_145MHz_16_ridge_coords1.txt',
                                        'C:/JetModelling_FromData/3C31_52MHz_52_ridge_coords1.txt',
                                        'C:/JetModelling_FromData/3C31_145MHz_49_ridge_coords1.txt',
                                        'C:/JetModelling_FromData/3C31_52MHz_38_ridge_coords1.txt',
                                        'C:/JetModelling_FromData/3C31_360MHz_14_ridge_coords1.txt',
                                        'C:/JetModelling_FromData/3C31_360MHz_44_ridge_coords1.txt',
                                        'C:/JetModelling_FromData/3C31_327MHz_BC_IM_coords1.txt'])
ridgelines_from_data_side2s = np.array(['C:/JetModelling_FromData/3C31_1.6GHz_ridge_coords2.txt',                   # Input ridgeline data file for side2
                                        'C:/JetModelling_FromData/3C31_360MHz_9_ridge_coords2.txt',
                                        'C:/JetModelling_FromData/3C31_615MHz_ridge_coords2.txt',
                                        'C:/JetModelling_FromData/3C31_145MHz_16_ridge_coords2.txt',
                                        'C:/JetModelling_FromData/3C31_52MHz_52_ridge_coords2.txt',
                                        'C:/JetModelling_FromData/3C31_145MHz_49_ridge_coords2.txt',
                                        'C:/JetModelling_FromData/3C31_52MHz_38_ridge_coords2.txt',
                                        'C:/JetModelling_FromData/3C31_360MHz_14_ridge_coords2.txt',
                                        'C:/JetModelling_FromData/3C31_360MHz_44_ridge_coords2.txt',
                                        'C:/JetModelling_FromData/3C31_327MHz_BC_IM_coords2.txt'])

###########################################################################################################
# Parameters used for skeletonize ridgelines (these parameters are highly sensitive to the map).
# Modify these parameters to achieve the best ridgeline. Run multiple times with the ridgeline_only flag
# set to True until the best ridgeline is achieved.
###########################################################################################################
CutdownSize0s =            np.array([1000,1270,1000,1000,1000,1000,1000,1000,1000,1000])                            # Cut-down size of image (y axis) for skeletonize
CutDownSize1s =            np.array([1000,1270,1000,1000,1000,1000,1000,1000,1000,1000])                            # Cut-down size of image (x axis) for skeletonize
GaussSigmaFilters =        np.array([35,40,35,35,35,35,35,35,35,35])                                                # Sigma level for thresholding
ContoursLevelPercs =       np.array([80,80,80,80,80,80,80,80,80,80])                                                # Percentile level for finding contours
MaxRemoveSmallHolesAreas = np.array([200,1000,1000,1000,1000,1000,1000,1000,1000,1000])                             # Maximum area of "holes" in skeleton that will be removed
MaximumLoopJumpPixelss =   np.array([20,20,20,20,20,20,20,20,20,20])                                                # Maximum jump between points, used in finding "loops"
nSig_ss =                  np.array([12,20,20,20,20,20,20,20,20,20])                                                # The multiple of sigma for RMS reduction; nan if not required
SplitInnerOuterSkeletons = np.array([True,True,True,True,True,True,True,True,True,True])                            # Flag for joining together skeletons for inner and outer jets
nSig_s_outers =            np.array([nan,nan,nan,nan,nan,nan,nan,nan,nan,nan])                                      # Value used if joining together skeletons for inner and outer jets
JoinInterpolatePointss =   np.array([6,30,6,6,6,6,6,6,6,6])                                                         # Number of points in the smoothing interpolation at the join

###########################################################################################################
# Parameters used for ridgelines
###########################################################################################################
Rs  = np.array([5,5,5,3,3,3,3,3,3,3])                                                                               # Step size of ridgeline in pixels

###########################################################################################################
# Parameters used for searching for edges
###########################################################################################################
search_angles  = np.array([6,6,5,12,4,12,12,4,4,4])                                                                 # Edgepoint search angle in degrees

###########################################################################################################
# Parameters used for map plotting.
###########################################################################################################
ImFractions  = np.array([1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0])                                                  # The fraction of the source the final image is cut down to for plotting
vmins        = np.array([0,0,0,0,0,0,0,0,0,0])                                                                      # Linear mapping colour range minimum
vmaxs        = np.array([0.010,0.010,0.010,0.080,2.000,1.200,2.000,0.030,0.030,0.100])                              # Linear mapping colour range maximum

#############################################

def InitialiseMap(current_map_number):

    """
    Initialises all map-specific parameter values for the current map number

    Parameters
    -----------
    current_map_number - integer, zero-based
    """
    global map_number

    global map_file                                 # FITS map file
    global rdel                                     # Equivalent pixel value for RA in FITS file in degrees
    global ddel                                     # Equivalent pixel value for Dec in FITS file in degrees
    global beamsize                                 # Beam size (width along semi-major axis) in pixels
    global beamarea                                 # Beam area in pixels squared
    global freq                                     # Observation frequency
    global sRA                                      # Map centre RA in degrees
    global sDec                                     # Map centre Dec in degrees
    global mCentre                                  # Map centre (x,y) in pixels
    global sSize                                    # Source size in pixels (x,y sides of containing rectangle, centred on mCentre)
    global bgRMS                                    # Background flux RMS value in Jy/beam
    global bgMean                                   # Background flux mean pixel value in Jy/beam
    global rmSource                                 # Data to remove bright stars (centre x, centre y, +/- no. of pixels)

    global equiv_R_factor                           # Factor which determines equivalent distances on multiple maps
    global max_beamsize                             # Maximum beamsize for multiple jets

    global CutdownSize0                             # Cut-down size of image (y axis) for skeletonize
    global CutDownSize1                             # Cut-down size of image (x axis) for skeletonize
    global GaussSigmaFilter                         # Sigma level for thresholding
    global ContoursLevelPerc                        # Percentile level for finding contours
    global MaxRemoveSmallHolesArea                  # Maximum area of "holes" in skeleton that will be removed
    global MaximumLoopJumpPixels                    # Maximum jump between points, used in finding "loops"
    global nSig_s                                   # The multiple of sigma for RMS reduction; nan if not required
    global SplitInnerOuterSkeleton                  # Flag for joining together skeletons for inner and outer jets
    global nSig_s_outer                             # Value used if joining together skeletons for inner and outer jets
    global JoinInterpolatePoints                    # Number of points in the smoothing interpolation at the join

    global ridgelines_from_data_side1               # Input ridgeline data file for side1
    global ridgelines_from_data_side2               # Input ridgeline data file for side2

    global R                                        # Step size of ridgeline in pixels
    global search_angle                             # Edgepoint search angle in degrees
    global ImFraction                               # The fraction of the source the final image is cut down to for plotting
    global vmin                                     # Linear mapping colour range minimum
    global vmax                                     # Linear mapping colour range maximum

    # Set the map number
    map_number = current_map_number

    # Initialise all map-specific parameter values for this map number
    map_file = map_files[map_number]

    rdel = rdels[map_number]; ddel = ddels[map_number]
    sRA = sRAs[map_number]; sDec = sDecs[map_number]
    mCentre = mCentres[map_number]
    freq = freqs[map_number]
    beamsize = beamsizes[map_number]; beamarea = beamareas[map_number]
    bgRMS = bgRMSs[map_number]; bgMean = bgMeans[map_number]
    sSize = sSizes[map_number]
    rmSource = rmSources[map_number]
    equiv_R_factor = ddels[0] / ddels[map_number]
    max_beamsize = np.max(beamsizes)

    ridgelines_from_data_side1 = ridgelines_from_data_side1s[map_number]
    ridgelines_from_data_side2 = ridgelines_from_data_side2s[map_number]

    R = Rs[map_number]
    search_angle = search_angles[map_number]
    ImFraction = ImFractions[map_number]; vmin = vmins[map_number]; vmax = vmaxs[map_number]

    CutdownSize0 = CutdownSize0s[map_number]; CutDownSize1 = CutDownSize1s[map_number]
    GaussSigmaFilter = GaussSigmaFilters[map_number]
    ContoursLevelPerc = ContoursLevelPercs[map_number]
    MaxRemoveSmallHolesArea = MaxRemoveSmallHolesAreas[map_number]
    MaximumLoopJumpPixels = MaximumLoopJumpPixelss[map_number]
    nSig_s = nSig_ss[map_number]
    SplitInnerOuterSkeleton = SplitInnerOuterSkeletons[map_number]; nSig_s_outer = nSig_s_outers[map_number]; JoinInterpolatePoints = JoinInterpolatePointss[map_number]

    print(' ')
    print('--------------------------------------------------------------------------------------')
    print('Starting modelling for ' + sName + ' - map ' + str(map_number+1) + ' (' + map_file + ')')
    print('--------------------------------------------------------------------------------------')
