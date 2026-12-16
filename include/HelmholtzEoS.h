#ifndef __HELMHOLTZEOS_H__
#define __HELMHOLTZEOS_H__



#include "CUFLU.h"
#include "PhysicalConstant.h"


#define HELM_TABLE_NVAR      21     // number of variables in the Helmholtz EoS table


// constants for Helmholtz EOS
const double FourThirdPi     = 4.0/3.0 * M_PI;
const double Kelvin2MeV      = Const_kB_eV * 1.0e-6;
const double Const_kB_NA     = Const_kB * Const_NA;                          // constant
const double Const_sigma     = 5.670367e-5;                                  // constant
const double Const_rad_a     = 4*Const_sigma / Const_c;                      // constant
const double Const_rad_ai3   = Const_rad_a / 3.0;                            // constant
const double Const_qe        = 4.803204673e-10;                              // constant
const double Const_esqu      = Const_qe * Const_qe;                          // constant
const double Const_sioncon   = ( Const_amu * Const_kB ) /
                               ( 2.0 * M_PI * Const_Planck * Const_Planck ); // constant

const double Const_a1        = -0.898004;  // constant a1
const double Const_b1        =  0.96786;   // constant b1
const double Const_c1        =  0.220703;  // constant c1
const double Const_d1        = -0.86097;   // constant d1
const double Const_e1        =  2.5269;    // constant e1
const double Const_a2        =  0.29561;   // constant a2
const double Const_b2        =  1.9885;    // constant b2
const double Const_c2        =  0.288675;  // constant c2

const double Const_tlo       = 3.0;        // lower limit of temperature
const double Const_thi       = 13.0;       // upper limit of temperature

const double Const_dlo       = -12.0;      // lower limit of density
const double Const_dhi       = 15.0;       // upper limit of density


// variable indices for the Helmholtz EoS
#define PSI0                  0     // psi0
#define DPSI0                 1     // dpsi0
#define DDPSI0                2     // ddpsi0
#define PSI1                  3     // psi1
#define DPSI1                 4     // dpsi1
#define DDPSI1                5     // ddpsi1
#define PSI2                  6     // psi2
#define DPSI2                 7     // dpsi2
#define DDPSI2                8     // ddpsi2
#define XPSI0                 9     // xpsi0
#define XDPSI0               10     // xdpsi0
#define XPSI1                11     // xpsi1
#define XDPSI1               12     // xdpsi1


// output indices of Helm_eos_DensTemp()
#define HELM_DT_NOUT          8     // number of output variables
#define HELM_DT_PRES          0     // pressure                                   (dyne/cm^2)
#define HELM_DT_ENER          1     // specific internal energy                   (erg/g)
#define HELM_DT_ENTR          2     // specific entropy                           (erg/g/K)
#define HELM_DT_DPDT          3     // d(pressure)/d(temperature)                 (dyne/cm^2/K)
#define HELM_DT_DEDT          4     // d(specific internal energy)/d(temperature) (erg/g/K)
#define HELM_DT_DSDT          5     // d(specific entropy)/d(temperature)         (erg/g/K^2)
#define HELM_DT_DPDD          6     // d(pressure)/d(density)                     (dyne/cm^2/(g/cm^3))
#define HELM_DT_SOUND         7     // sound speed                                (cm/s)


// standalone Helmholtz EoS (EOS_HELMHOLTZ)
#define HELM_TABLE_NPTR       5     // number of table pointers to be sent to GPU

// table indices
#define HELM_TAB_TABLE        0     // Helmholtz free energy and its derivatives
#define HELM_TAB_DD           1     // density     spacings
#define HELM_TAB_DT           2     // temperature spacings
#define HELM_TAB_DENS         3     // density     grid
#define HELM_TAB_TEMP         4     // temperature grid

// auxiliary array indices
#define HELM_AUX_DENS2CGS     0     // AuxArray_Flt: convert density    to cgs
#define HELM_AUX_PRES2CGS     1     // AuxArray_Flt: convert pressure   to cgs
#define HELM_AUX_VSQR2CGS     2     // AuxArray_Flt: convert velocity^2 to cgs
#define HELM_AUX_PRES2CODE    3     // AuxArray_Flt: convert pressure   to code unit
#define HELM_AUX_VSQR2CODE    4     // AuxArray_Flt: convert velocity^2 to code unit

#define HELM_AUX_IMAX         0     // AuxArray_Int: number of density     points in the table
#define HELM_AUX_JMAX         1     // AuxArray_Int: number of temperature points in the table

// EoS modes (same as NUC_MODE_* in NuclearEoS.h)
#define HELM_MODE_ENGY        0     // energy      mode
#define HELM_MODE_TEMP        1     // temperature mode
#define HELM_MODE_ENTR        2     // entropy     mode
#define HELM_MODE_PRES        3     // pressure    mode

// variable indices for EoS_General_Helmholtz()
#define HELM_VAR_IDX_PRES     0     // pressure
#define HELM_VAR_IDX_EINT     1     // internal energy density
#define HELM_VAR_IDX_ENTR     2     // entropy
#define HELM_VAR_IDX_CSQR     3     // sound speed squared
#define HELM_VAR_IDX_TEMP     4     // temperature

// error codes of Helm_eos_FindTemp()
#define HELM_ERR_NONE         0     // no error
#define HELM_ERR_BELOW        1     // target value lies below the table (T < 10^Const_tlo)
#define HELM_ERR_ABOVE        2     // target value lies above the table (T > 10^Const_thi)
#define HELM_ERR_NOCONV       3     // the iteration does not converge
#define HELM_ERR_INPUT        4     // invalid input


// lower bound of the electron-positron pressure derivative with density
#ifdef FLOAT8
const real Helm_Tolerance = 1e-10;
#else
const real Helm_Tolerance = 1e-6;
#endif


#endif // #ifndef __HELMHOLTZEOS_H__
