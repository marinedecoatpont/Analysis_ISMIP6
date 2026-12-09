#Modify for specific simulation
PATH_SIMU = f'/Users/lebescom'
PATH_IF = '/Users/lebescom/Documents/Code/DATA/Ligroundf'
PATH_OUT = f'/Users/lebescom/Documents/Code/DATA/ISMIP6'
PATH_DATA = f'/Users/lebescom/Documents/Code/DATA'
#TODO: faire un chekck pour savoir sir le dossier existe

#------------
#Parameters
#------------
SEC_PER_YEAR = 365.25 * 24 * 3600
RHO_ICE = 917
RHO_OCEAN = 1027
RHO_WATER = 1000
SEA_LEVEL = 0.0        # m
A_OCEAN = 3.625e14     # m2 Goelzer et al. 2020
RESO = 4000**2          # m2
CONVERT_TO_Gt = RESO * 3600*24*365 / 1e12 # kg to Gt
GRAVITY = 9.81          # m/s2
GLEN_N = 3.0
EXPOS = 1.0 #regarder comment definir bien cet exposant

BASIN_NAMES = {
    1: 'Filchner Ronne',
    2: 'Strancomb Brunt - Riiser Larsen',
    3: 'DML - Fimbul',
    4: 'DML - Baudouin',
    5: 'Enderby Land',
    6: 'Amery',
    7: 'West-Shackleton',
    8: 'Totten',
    9: 'Merts - Ninns L - Cook',
    10: 'Victoria Land - Cape Adare',
    11: 'Drygalski',
    12: 'Ross',
    13: 'Getz',
    14: 'Amundsen',
    15: 'Bellinghausen',
    16: 'Penisula - Georges IV',
    17: 'Penisula - Palmer Deep',
    18: 'Penisula - Larsen C',
    19: 'Penisula - Mont Jackson',
}

MODELS = {
    "DC_ISSM"                     : 6,
    "IGE_ElmerIce"                : 6,
    "ILTS_SICOPOLIS"              : 14,
    "LSCE_GRISLI"                 : 14,
    "LSCE_GRISLI2"                : 14,
    "NCAR_CISM1"                  : 6,
    "NCAR_CISM2"                  : 10,
    "NORCE_CISM2-MAR364-ERA-t1"   : 6,
    "PIK_PISM"                    : 8,
    "UCIJPL_ISSM"                 : 14,
    "UCM_Yelmo"                   : 14,
    "ULB_fETISh-KoriBU1"          : 14,
    "ULB_fETISh-KoriBU2"          : 14,
    "UNN_Ua"                      : 30,
    "UTAS_ElmerIce"               : 6,
    "VUB_AISMPALEO"               : 10,
    "VUW_PISM1"                   : 10,
    "VUW_PISM2"                   : 10,
}

#dh/dt
ICESAT_GROUND_FILE = '/Users/lebescom/Documents/Code/DATA/ICESat2/AIS_mass_change.h5'
ICESAT_SHELF_FILE  = '/Users/lebescom/Documents/Code/DATA/ICESat2/ICE1_ICE2_AnIS_dHdt_2003_2018_R209_05KM_FLOAT_MASS_F2.h5'


#Bedrock
BEDMACHINE_PATH = '/Users/lebescom/Documents/Code/DATA/BedMachine/BedMachineAntarctica-v03.nc'
MEASURES_PATH   = '/Users/lebescom/Documents/Code/DATA/NSIDC-0782_1-20260914_081312/ANT_G1920_GroundedIceHeight_v01.nc'
BEDMACHINE_IF_PATH = ("/Users/lebescom/Documents/Code/DATA/BedMachine/ligroundf_bedmachine_all_test.nc")
BASINS_PATH = ("/Users/lebescom/Documents/Code/DATA/Basins_Zwally_16km.nc")
N_BASINS = 28