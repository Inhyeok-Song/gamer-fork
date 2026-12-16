#ifndef __NUCLEAREOS_H__
#define __NUCLEAREOS_H__



#include "CUFLU.h"


#define NUC_TABLE_NVAR       16     // number of variables in the Nuclear EoS table
#ifdef  HYBRID_EOS
#define NUC_TABLE_NPTR       17     // number of table pointers to be sent to GPU
#else
#define NUC_TABLE_NPTR       10     // number of table pointers to be sent to GPU
#endif


// auxiliary array indices
#define NUC_AUX_ESHIFT        0     // AuxArray_Flt: energy_shift
#define NUC_AUX_DENS2CGS      1     // AuxArray_Flt: convert density    to cgs
#define NUC_AUX_PRES2CGS      2     // AuxArray_Flt: convert pressure   to cgs
#define NUC_AUX_VSQR2CGS      3     // AuxArray_Flt: convert velocity^2 to cgs
#define NUC_AUX_PRES2CODE     4     // AuxArray_Flt: convert pressure   to code unit
#define NUC_AUX_VSQR2CODE     5     // AuxArray_Flt: convert velocity^2 to code unit
#define NUC_AUX_KELVIN2MEV    6     // AuxArray_Flt: convert kelvin     to MeV
#define NUC_AUX_MEV2KELVIN    7     // AuxArray_Flt: convert MeV        to kelvin
#define NUC_AUX_M_kB          8     // AuxArray_Flt: mean molecular weight*atomic mass unit/
                                    //               Bolzmann constant*(UNIT_E/UNIT_M)
#ifdef HYBRID_EOS
#define NUC_AUX_DENS_STOP     9     // AuxArray_Flt: density     below which the Helmholtz EoS is used (if T < HELM_TEMP_STOP)
#define NUC_AUX_DENS_TRANS   10     // AuxArray_Flt: density     above which the nuclear   EoS is used
#define NUC_AUX_TEMP_STOP    11     // AuxArray_Flt: temperature below which the Helmholtz EoS is used (if rho < HELM_DENS_STOP)
#define NUC_AUX_TEMP_TRANS   12     // AuxArray_Flt: temperature above which the nuclear   EoS is used
#define NUC_AUX_OFF_YE0      13     // AuxArray_Flt: first Ye   of the offset table
#define NUC_AUX_OFF_DYE      14     // AuxArray_Flt: Ye   spacing of the offset table
#define NUC_AUX_OFF_SUMY0    15     // AuxArray_Flt: first SumY of the offset table
#define NUC_AUX_OFF_DSUMY    16     // AuxArray_Flt: SumY spacing of the offset table
#define NUC_AUX_DENS_LNI     17     // AuxArray_Flt: 1/ln(HELM_DENS_TRANS/HELM_DENS_STOP)
#define NUC_AUX_TEMP_LNI     18     // AuxArray_Flt: 1/ln(HELM_TEMP_TRANS/HELM_TEMP_STOP)
#endif

#define NUC_AUX_NRHO          0     // AuxArray_Int: nrho
#define NUC_AUX_NTORE         1     // AuxArray_Int: ntemp/neps
#define NUC_AUX_NYE           2     // AuxArray_Int: nye
#define NUC_AUX_NRHO_MODE     3     // AuxArray_Int: nrho_mode
#define NUC_AUX_NMODE         4     // AuxArray_Int: nmode
#define NUC_AUX_NYE_MODE      5     // AuxArray_Int: nye_mode
#define NUC_AUX_INT_AUX       6     // AuxArray_Int: interpolation scheme for auxiliary   table
#define NUC_AUX_INT_MAIN      7     // AuxArray_Int: interpolation scheme for Nuclear EoS table
#define NUC_AUX_HELM_I        8     // AuxArray_Int: Helmholtz EoS table row    size
#define NUC_AUX_HELM_J        9     // AuxArray_Int: Helmholtz EoS table column size
#define NUC_AUX_OFF_NYE      10     // AuxArray_Int: number of Ye   in the offset table
#define NUC_AUX_OFF_NSUMY    11     // AuxArray_Int: number of SumY in the offset table
#define NUC_AUX_TAB_NRHO     12     // AuxArray_Int: number of densities     in the blend table
#define NUC_AUX_TAB_NTEMP    13     // AuxArray_Int: number of temperatures in the blend table


// table indices
#define NUC_TAB_ALL           0     // alltables
#define NUC_TAB_ALL_MODE      1     // alltables_mode
#define NUC_TAB_RHO           2     // logrho
#define NUC_TAB_TORE          3     // logtemp/logenergy
#define NUC_TAB_YE            4     // yes
#define NUC_TAB_RHO_MODE      5     // logrho_mode
#define NUC_TAB_EORT_MODE     6     // logenergy_mode/logtemp_mode
#define NUC_TAB_ENTR_MODE     7     // entr_mode
#define NUC_TAB_PRES_MODE     8     // logprss_mode
#define NUC_TAB_YE_MODE       9     // yes_mode
#ifdef HYBRID_EOS
#define NUC_TABLE_HELM       10     // Helmholtz table
#define NUC_TABLE_HELM_DD    11     // derivative of density
#define NUC_TABLE_HELM_DT    12     // derivative of temperature
#define NUC_TABLE_HELM_DENS  13     // density
#define NUC_TABLE_HELM_TEMP  14     // temperature
#define NUC_TABLE_HYB_OFF    15     // energy and entropy offsets of the Helmholtz EoS (Ye, SumY)
#define NUC_TABLE_HYB_TAB    16     // tabulated hybrid EoS (rho, T, Ye, SumY)
#endif


// EoS modes
#define NUC_MODE_ENGY         0     // energy      mode
#define NUC_MODE_TEMP         1     // temperature mode
#define NUC_MODE_ENTR         2     // entropy     mode
#define NUC_MODE_PRES         3     // pressure    mode


// variable indices in the Nuclear EoS table and auxiliary table
#define NUC_VAR_IDX_PRES      0     // pressure
#define NUC_VAR_IDX_EORT      1     // internal energy (temperature-based table)
                                    // temperature     (energy-based      table)
#define NUC_VAR_IDX_ENTR      2     // entropy
#define NUC_VAR_IDX_MUNU      3     // mu_e - mu_n + mu_p
#define NUC_VAR_IDX_CSQR      4     // sound speed squared
#define NUC_VAR_IDX_MUHAT     5     // mu_n - mu_p
#define NUC_VAR_IDX_MUE       6     // electron chemical potential (includes rest mass)
#define NUC_VAR_IDX_MUP       7     // proton   chemical potential
#define NUC_VAR_IDX_MUN       8     // neutron  chemical potential
#define NUC_VAR_IDX_XA        9     // alpha particle        mass fraction
#define NUC_VAR_IDX_XH       10     // average heavy nucleus mass fraction
#define NUC_VAR_IDX_XN       11     // neutron               mass fraction
#define NUC_VAR_IDX_XP       12     // proton                mass fraction
#define NUC_VAR_IDX_ABAR     13     // average heavy nucleus mass number
#define NUC_VAR_IDX_ZBAR     14     // average heavy nucleus atomic number
#define NUC_VAR_IDX_GAMMA    15     // adiabatic index


#ifdef HYBRID_EOS
// output indices of Hybrid_eos_DensTemp()
#define HYB_DT_NOUT           9     // number of output variables
#define HYB_DT_PRES           0     // pressure                                   (dyne/cm^2)
#define HYB_DT_ENER           1     // specific internal energy                   (erg/g, including the energy shift)
#define HYB_DT_ENTR           2     // specific entropy                           (erg/g/K)
#define HYB_DT_DPDT           3     // d(pressure)/d(temperature)                 (dyne/cm^2/K)
#define HYB_DT_DEDT           4     // d(specific internal energy)/d(temperature) (erg/g/K)
#define HYB_DT_DSDT           5     // d(specific entropy)/d(temperature)         (erg/g/K^2)
#define HYB_DT_DPDD           6     // d(pressure)/d(density)                     (dyne/cm^2/(g/cm^3))
#define HYB_DT_CSQR           7     // sound speed squared                        (cm^2/s^2)
#define HYB_DT_WEIGHT         8     // weight of the Helmholtz EoS                (dimensionless)

// optional outputs of Hybrid_eos_DensTemp()
// --> internal energy, entropy, and their temperature derivatives are always computed
#define HYB_NEED_PRES         1     // pressure and d(pressure)/d(temperature)
#define HYB_NEED_CSQR         2     // sound speed squared and d(pressure)/d(density) (also computes HYB_NEED_PRES)
#define HYB_NEED_ALL          ( HYB_NEED_PRES | HYB_NEED_CSQR )

// variables of the offset table NUC_TABLE_HYB_OFF
#define HYB_OFF_NVAR          2     // number of variables
#define HYB_OFF_ENER          0     // energy  offset (erg/g)
#define HYB_OFF_ENTR          1     // entropy offset (erg/g/K)

// variables of the blend table NUC_TABLE_HYB_TAB
// --> table layout: Table[ irho + NRho*( itemp + NTemp*( iYe + NYe*( iSumY + NSumY*v ) ) ) ]
// --> nodes: the densities/temperatures of the nuclear EoS table refined by HYB_TAB_REFINE and the Ye/SumY of
//            the offset table
#define HYB_TAB_REFINE        2     // refinement factor of the blend table in density and temperature
#define HYB_TAB_NVAR          4     // number of variables
#define HYB_TAB_PRES          0     // log10(pressure in dyne/cm^2)
#define HYB_TAB_ENER          1     // specific internal energy in erg/g (including the energy shift of the nuclear EoS table)
#define HYB_TAB_ENTR          2     // entropy in kB/baryon
#define HYB_TAB_CSQR          3     // sound speed squared in cm^2/s^2

// return status of Hybrid_eos_Tab()
#define HYB_TAB_STATUS_DONE   0     // done
#define HYB_TAB_STATUS_NUC    1     // use the nuclear EoS alone (above the blend table in temperature)
#define HYB_TAB_STATUS_EXACT  2     // evaluate the blend directly (outside the blend table otherwise)
#endif


// Tolerance for Newton-Raphson or bisection methods in temperature driver
#ifdef FLOAT8
const real Tolerance = 1e-10;
#else
const real Tolerance = 1e-6;
#endif


#endif // __NUCLEAREOS_H__
