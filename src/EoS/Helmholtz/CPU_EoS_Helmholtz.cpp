#include "HelmholtzEoS.h"
#ifdef __CUDACC__
#include "CUDA_CheckError.h"
#include "CUFLU_Shared_FluUtility.cu"
#endif

#if ( MODEL == HYDRO  &&  EOS == EOS_HELMHOLTZ )



#ifdef __CUDACC__

#include "HelmholtzEoS.cu"

__device__ static void EoS_General_Helmholtz( const int Mode, real Out[], const real In_Flt[], const int In_Int[],
                                              const double AuxArray_Flt[], const int AuxArray_Int[],
                                              const void *const Table[EOS_NTABLE_MAX] );

#else

// global variables
extern int     g_helm_imax;
extern int     g_helm_jmax;
extern double *g_helmholtz_table;
extern double *g_helmholtz_dd;
extern double *g_helmholtz_dt;
extern double *g_helm_dens;
extern double *g_helm_temp;


// prototypes
int  Helm_eos_FindTemp( double *Out, double *Temp_Kelv, const double Dens_CGS, const double Var,
                        const double Ye, const real abar, const real zbar, const double Temp_IG_Kelv,
                        const int keymode, const double rfeps, const int imax, const int jmax,
                        const double *helmholtz_table, const double *helmholtz_dd, const double *helmholtz_dt,
                        const double *helm_dens, const double *helm_temp );
void Helm_eos_ReadTable( char *helmeos_table_name );
void CUAPI_PassHelmholtzEoSTable2GPU();

static void EoS_General_Helmholtz( const int Mode, real Out[], const real In_Flt[], const int In_Int[],
                                   const double AuxArray_Flt[], const int AuxArray_Int[],
                                   const void *const Table[EOS_NTABLE_MAX] );

#endif // #ifdef __CUDACC__ ... else ...




/********************************************************
1. Helmholtz EoS (EOS_HELMHOLTZ)
   --> Timmes & Swesty (2000): ions, electrons and positrons, radiation, and Coulomb corrections
   --> Composition is given by the passive scalars Ye and SumY = sum_i X_i/A_i = 1/Abar
       with Zbar = Ye*Abar

2. This file is shared by both CPU and GPU

   GPU_EoS_Helmholtz.cu -> CPU_EoS_Helmholtz.cpp

3. Three steps are required to implement an EoS

   I.   Set EoS auxiliary arrays
   II.  Implement EoS conversion functions
   III. Set EoS initialization functions

4. All EoS conversion functions must be thread-safe and
   not use any global variable

5. When an EoS conversion function fails, it returns NAN
   in order to trigger auto-correction such as
   "OPT__1ST_FLUX_CORR" and "AUTO_REDUCE_DT"
********************************************************/



// =============================================
// I. Set EoS auxiliary arrays
// =============================================

//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_SetAuxArray_Helmholtz
// Description :  Set the auxiliary arrays AuxArray_Flt/Int[]
//
// Note        :  1. Invoked by EoS_Init_Helmholtz()
//                2. AuxArray_Flt/Int[] have the size of EOS_NAUX_MAX defined in Macro.h (default = 20)
//                3. Add "#ifndef __CUDACC__" since this routine is only useful on CPU
//
// Parameter   :  AuxArray_Flt/Int : Floating-point/Integer arrays to be filled up
//
// Return      :  AuxArray_Flt/Int[]
//-------------------------------------------------------------------------------------------------------
#ifndef __CUDACC__
void EoS_SetAuxArray_Helmholtz( double AuxArray_Flt[], int AuxArray_Int[] )
{

   AuxArray_Flt[HELM_AUX_DENS2CGS ] = UNIT_D;
   AuxArray_Flt[HELM_AUX_PRES2CGS ] = UNIT_P;
   AuxArray_Flt[HELM_AUX_VSQR2CGS ] = SQR( UNIT_V );
   AuxArray_Flt[HELM_AUX_PRES2CODE] = 1.0 / UNIT_P;
   AuxArray_Flt[HELM_AUX_VSQR2CODE] = 1.0 / SQR( UNIT_V );

   AuxArray_Int[HELM_AUX_IMAX     ] = g_helm_imax;
   AuxArray_Int[HELM_AUX_JMAX     ] = g_helm_jmax;

} // FUNCTION : EoS_SetAuxArray_Helmholtz
#endif // #ifndef __CUDACC__



// =============================================
// II. Implement EoS conversion functions
//     (1) EoS_DensEint2Pres_*
//     (2) EoS_DensPres2Eint_*
//     (3) EoS_DensPres2CSqr_*
//     (4) EoS_DensEint2Temp_* [OPTIONAL]
//     (5) EoS_DensTemp2Pres_* [OPTIONAL]
//     (6) EoS_DensEint2Entr_* [OPTIONAL]
//     (7) EoS_General_*       [OPTIONAL]
// =============================================

//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_DensEint2Pres_Helmholtz
// Description :  Convert gas mass density and internal energy density to gas pressure
//
// Note        :  1. Internal energy density here is per unit volume instead of per unit mass
//                2. See EoS_SetAuxArray_Helmholtz() for the values stored in AuxArray_Flt/Int[]
//                3. Invoke EoS_General_Helmholtz()
//
// Parameter   :  Dens_Code    : Gas mass density            (in code unit)
//                Eint_Code    : Gas internal energy density (in code unit)
//                Passive_Code : Passive scalars             (in code unit)
//                AuxArray_*   : Auxiliary arrays (see the Note above)
//                Table        : EoS tables
//
// Return      :  Gas pressure (in code unit)
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE_NOINLINE
static real EoS_DensEint2Pres_Helmholtz( const real Dens_Code, const real Eint_Code, const real Passive_Code[],
                                         const double AuxArray_Flt[], const int AuxArray_Int[],
                                         const void *const Table[EOS_NTABLE_MAX] )
{

   const int  NTarget = 1;
         int  In_Int[NTarget+1];
         real In_Flt[4], Out[NTarget+1];

   In_Flt[0] = Dens_Code;
   In_Flt[1] = Eint_Code;
   In_Flt[2] = Passive_Code[ YE   - NCOMP_FLUID ] / Dens_Code;
   In_Flt[3] = Passive_Code[ SUMY - NCOMP_FLUID ] / Dens_Code;

   In_Int[0] = NTarget;
   In_Int[1] = HELM_VAR_IDX_PRES;

   EoS_General_Helmholtz( HELM_MODE_ENGY, Out, In_Flt, In_Int, AuxArray_Flt, AuxArray_Int, Table );

   return Out[0];

} // FUNCTION : EoS_DensEint2Pres_Helmholtz



//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_DensPres2Eint_Helmholtz
// Description :  Convert gas mass density and pressure to gas internal energy density
//
// Note        :  1. See EoS_DensEint2Pres_Helmholtz()
//
// Parameter   :  Dens_Code    : Gas mass density (in code unit)
//                Pres_Code    : Gas pressure     (in code unit)
//                Passive_Code : Passive scalars  (in code unit)
//                AuxArray_*   : Auxiliary arrays (see the Note above)
//                Table        : EoS tables
//
// Return      :  Gas internal energy density (in code unit)
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE_NOINLINE
static real EoS_DensPres2Eint_Helmholtz( const real Dens_Code, const real Pres_Code, const real Passive_Code[],
                                         const double AuxArray_Flt[], const int AuxArray_Int[],
                                         const void *const Table[EOS_NTABLE_MAX] )
{

   const int  NTarget = 1;
         int  In_Int[NTarget+1];
         real In_Flt[4], Out[NTarget+1];

   In_Flt[0] = Dens_Code;
   In_Flt[1] = Pres_Code;
   In_Flt[2] = Passive_Code[ YE   - NCOMP_FLUID ] / Dens_Code;
   In_Flt[3] = Passive_Code[ SUMY - NCOMP_FLUID ] / Dens_Code;

   In_Int[0] = NTarget;
   In_Int[1] = HELM_VAR_IDX_EINT;

   EoS_General_Helmholtz( HELM_MODE_PRES, Out, In_Flt, In_Int, AuxArray_Flt, AuxArray_Int, Table );

   return Out[0];

} // FUNCTION : EoS_DensPres2Eint_Helmholtz



//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_DensPres2CSqr_Helmholtz
// Description :  Convert gas mass density and pressure to sound speed squared
//
// Note        :  1. See EoS_DensEint2Pres_Helmholtz()
//
// Parameter   :  Dens_Code    : Gas mass density (in code unit)
//                Pres_Code    : Gas pressure     (in code unit)
//                Passive_Code : Passive scalars  (in code unit)
//                AuxArray_*   : Auxiliary arrays (see the Note above)
//                Table        : EoS tables
//
// Return      :  Sound speed squared (in code unit)
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE_NOINLINE
static real EoS_DensPres2CSqr_Helmholtz( const real Dens_Code, const real Pres_Code, const real Passive_Code[],
                                         const double AuxArray_Flt[], const int AuxArray_Int[],
                                         const void *const Table[EOS_NTABLE_MAX] )
{

   const int  NTarget = 1;
         int  In_Int[NTarget+1];
         real In_Flt[4], Out[NTarget+1];

   In_Flt[0] = Dens_Code;
   In_Flt[1] = Pres_Code;
   In_Flt[2] = Passive_Code[ YE   - NCOMP_FLUID ] / Dens_Code;
   In_Flt[3] = Passive_Code[ SUMY - NCOMP_FLUID ] / Dens_Code;

   In_Int[0] = NTarget;
   In_Int[1] = HELM_VAR_IDX_CSQR;

   EoS_General_Helmholtz( HELM_MODE_PRES, Out, In_Flt, In_Int, AuxArray_Flt, AuxArray_Int, Table );

   return Out[0];

} // FUNCTION : EoS_DensPres2CSqr_Helmholtz



//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_DensEint2Temp_Helmholtz
// Description :  Convert gas mass density and internal energy density to gas temperature
//
// Note        :  1. Internal energy density here is per unit volume instead of per unit mass
//                2. Temperature is in kelvin
//                3. See EoS_DensEint2Pres_Helmholtz()
//
// Parameter   :  Dens_Code    : Gas mass density            (in code unit)
//                Eint_Code    : Gas internal energy density (in code unit)
//                Passive_Code : Passive scalars             (in code unit)
//                AuxArray_*   : Auxiliary arrays (see the Note above)
//                Table        : EoS tables
//
// Return      :  Gas temperature in kelvin
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE_NOINLINE
static real EoS_DensEint2Temp_Helmholtz( const real Dens_Code, const real Eint_Code, const real Passive_Code[],
                                         const double AuxArray_Flt[], const int AuxArray_Int[],
                                         const void *const Table[EOS_NTABLE_MAX] )
{

   const int  NTarget = 0;
         int  In_Int[NTarget+1];
         real In_Flt[4], Out[NTarget+1];

   In_Flt[0] = Dens_Code;
   In_Flt[1] = Eint_Code;
   In_Flt[2] = Passive_Code[ YE   - NCOMP_FLUID ] / Dens_Code;
   In_Flt[3] = Passive_Code[ SUMY - NCOMP_FLUID ] / Dens_Code;

   In_Int[0] = NTarget;

   EoS_General_Helmholtz( HELM_MODE_ENGY, Out, In_Flt, In_Int, AuxArray_Flt, AuxArray_Int, Table );

   return Out[0];

} // FUNCTION : EoS_DensEint2Temp_Helmholtz



//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_DensTemp2Pres_Helmholtz
// Description :  Convert gas mass density and temperature to gas pressure
//
// Note        :  1. Temperature is in kelvin
//                2. See EoS_DensEint2Pres_Helmholtz()
//
// Parameter   :  Dens_Code    : Gas mass density (in code unit)
//                Temp_Kelv    : Gas temperature  (in kelvin   )
//                Passive_Code : Passive scalars  (in code unit)
//                AuxArray_*   : Auxiliary arrays (see the Note above)
//                Table        : EoS tables
//
// Return      :  Gas pressure (in code unit)
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE_NOINLINE
static real EoS_DensTemp2Pres_Helmholtz( const real Dens_Code, const real Temp_Kelv, const real Passive_Code[],
                                         const double AuxArray_Flt[], const int AuxArray_Int[],
                                         const void *const Table[EOS_NTABLE_MAX] )
{

   const int  NTarget = 1;
         int  In_Int[NTarget+1];
         real In_Flt[4], Out[NTarget+1];

   In_Flt[0] = Dens_Code;
   In_Flt[1] = Temp_Kelv;
   In_Flt[2] = Passive_Code[ YE   - NCOMP_FLUID ] / Dens_Code;
   In_Flt[3] = Passive_Code[ SUMY - NCOMP_FLUID ] / Dens_Code;

   In_Int[0] = NTarget;
   In_Int[1] = HELM_VAR_IDX_PRES;

   EoS_General_Helmholtz( HELM_MODE_TEMP, Out, In_Flt, In_Int, AuxArray_Flt, AuxArray_Int, Table );

   return Out[0];

} // FUNCTION : EoS_DensTemp2Pres_Helmholtz



//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_DensEint2Entr_Helmholtz
// Description :  Convert gas mass density and internal energy density to gas entropy
//
// Note        :  1. Entropy is in kB per baryon
//                2. See EoS_DensEint2Pres_Helmholtz()
//
// Parameter   :  Dens_Code    : Gas mass density            (in code unit)
//                Eint_Code    : Gas internal energy density (in code unit)
//                Passive_Code : Passive scalars             (in code unit)
//                AuxArray_*   : Auxiliary arrays (see the Note above)
//                Table        : EoS tables
//
// Return      :  Gas entropy (in kB per baryon)
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE_NOINLINE
static real EoS_DensEint2Entr_Helmholtz( const real Dens_Code, const real Eint_Code, const real Passive_Code[],
                                         const double AuxArray_Flt[], const int AuxArray_Int[],
                                         const void *const Table[EOS_NTABLE_MAX] )
{

   const int  NTarget = 1;
         int  In_Int[NTarget+1];
         real In_Flt[4], Out[NTarget+1];

   In_Flt[0] = Dens_Code;
   In_Flt[1] = Eint_Code;
   In_Flt[2] = Passive_Code[ YE   - NCOMP_FLUID ] / Dens_Code;
   In_Flt[3] = Passive_Code[ SUMY - NCOMP_FLUID ] / Dens_Code;

   In_Int[0] = NTarget;
   In_Int[1] = HELM_VAR_IDX_ENTR;

   EoS_General_Helmholtz( HELM_MODE_ENGY, Out, In_Flt, In_Int, AuxArray_Flt, AuxArray_Int, Table );

   return Out[0];

} // FUNCTION : EoS_DensEint2Entr_Helmholtz



//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_General_Helmholtz
// Description :  General EoS converter: In_*[] -> Out[]
//
// Note        :  1. See EoS_DensEint2Pres_Helmholtz()
//                2. In_*[] and Out[] must NOT overlap
//                3. Support energy, temperature, entropy, and pressure modes:
//                   --> In_Flt[0] = mass density            in code unit
//                       In_Flt[1] = internal energy density in code unit (energy      mode)
//                                 = temperature             in kelvin    (temperature mode)
//                                 = entropy                 in kB/baryon (entropy     mode)
//                                 = pressure                in code unit (pressure    mode)
//                       In_Flt[2] = Ye                      dimensionless
//                       In_Flt[3] = SumY = 1/Abar           dimensionless
//                4. The thermodynamic variables returned in Out[] are specified in In_Int[]:
//                   --> In_Int[ 0] = number of thermodynamic variables to be returned
//                       In_Int[>0] = indices of thermodynamic variables (HELM_VAR_IDX_* defined in HelmholtzEoS.h)
//                5. The size of Out[] must at least be In_Int[0] + 1:
//                   --> Out[NTarget] stores the temperature (energy, entropy, and pressure modes) or
//                       the internal energy density (temperature mode)
//                6. Unit conversion is applied to the returned thermodynamic variables:
//                   --> internal energy density (in code unit)
//                       temperature             (in kelvin   )
//                       entropy                 (in kB/baryon)
//                       pressure                (in code unit)
//                       sound speed squared     (in code unit)
//                7. Return NAN in all Out[] if the EoS driver fails
//
// Parameter   :  Mode        : Which mode we will use
//                              --> Supported modes: HELM_MODE_ENGY (0)
//                                                   HELM_MODE_TEMP (1)
//                                                   HELM_MODE_ENTR (2)
//                                                   HELM_MODE_PRES (3)
//                Out         : Output array     (see the Note above)
//                In_*        : Input array      (see the Note above)
//                AuxArray_*  : Auxiliary arrays (see the Note above)
//                Table       : EoS tables
//
// Return      :  Out[]
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE_NOINLINE
static void EoS_General_Helmholtz( const int Mode, real Out[], const real In_Flt[], const int In_Int[],
                                   const double AuxArray_Flt[], const int AuxArray_Int[],
                                   const void *const Table[EOS_NTABLE_MAX] )
{

// check
#  ifdef GAMER_DEBUG
   if ( Out          == NULL )   printf( "ERROR : Out == NULL in %s !!\n", __FUNCTION__ );
   if ( In_Flt       == NULL )   printf( "ERROR : In_Flt == NULL in %s !!\n", __FUNCTION__ );
   if ( In_Int       == NULL )   printf( "ERROR : In_Int == NULL in %s !!\n", __FUNCTION__ );
   if ( AuxArray_Flt == NULL )   printf( "ERROR : AuxArray_Flt == NULL in %s !!\n", __FUNCTION__ );
   if ( AuxArray_Int == NULL )   printf( "ERROR : AuxArray_Int == NULL in %s !!\n", __FUNCTION__ );
#  endif


   const double Dens2CGS   = AuxArray_Flt[HELM_AUX_DENS2CGS ];
   const double Pres2CGS   = AuxArray_Flt[HELM_AUX_PRES2CGS ];
   const double sEint2CGS  = AuxArray_Flt[HELM_AUX_VSQR2CGS ];
   const double Pres2Code  = AuxArray_Flt[HELM_AUX_PRES2CODE];
   const double sEint2Code = AuxArray_Flt[HELM_AUX_VSQR2CODE];
   const int    Helm_I     = AuxArray_Int[HELM_AUX_IMAX     ];
   const int    Helm_J     = AuxArray_Int[HELM_AUX_JMAX     ];
   const double kB_NA      = Const_kB*Const_NA;

   const int    NTarget   = In_Int[0];
   const double Dens_Code = In_Flt[0];
   const double Dens_CGS  = Dens_Code * Dens2CGS;
   const double Ye        = In_Flt[2];
   const real   Abar      = (real)1.0 / In_Flt[3];
   const real   Zbar      = Abar * In_Flt[2];


// convert the input variable to cgs
   double Var_CGS;

   switch ( Mode )
   {
      case HELM_MODE_ENGY : Var_CGS = ( (double)In_Flt[1] / Dens_Code ) * sEint2CGS;  break;
      case HELM_MODE_TEMP : Var_CGS = In_Flt[1];                                       break;
      case HELM_MODE_ENTR : Var_CGS = In_Flt[1] * kB_NA;                               break;
      case HELM_MODE_PRES : Var_CGS = In_Flt[1] * Pres2CGS;                            break;
      default             : Var_CGS = NAN;                                             break;
   }


// invoke the Helmholtz EoS driver
// --> Temp_IG < 0.0: estimate the initial guess of temperature internally
   const double Temp_IG = -1.0;
   double Helm_Out[HELM_DT_NOUT], Temp_Kelv;

   const int Err = Helm_eos_FindTemp( Helm_Out, &Temp_Kelv, Dens_CGS, Var_CGS, Ye, Abar, Zbar, Temp_IG,
                                      Mode, Helm_Tolerance, Helm_I, Helm_J,
                                      (double*)Table[HELM_TAB_TABLE], (double*)Table[HELM_TAB_DD],
                                      (double*)Table[HELM_TAB_DT], (double*)Table[HELM_TAB_DENS],
                                      (double*)Table[HELM_TAB_TEMP] );

// trigger a *hard failure* if the EoS driver fails
   if ( Err != HELM_ERR_NONE )
   {
      for (int i=0; i<NTarget+1; i++)  Out[i] = NAN;

#     ifdef GAMER_DEBUG
      printf( "ERROR : Helmholtz EoS failed (error %d, mode %d) for Dens=%13.7e g/cm^3, Var=%13.7e, Ye=%13.7e, SumY=%13.7e in %s !!\n",
              Err, Mode, Dens_CGS, Var_CGS, Ye, In_Flt[3], __FUNCTION__ );
#     endif

      return;
   }


// output the requested variables in code unit
   for (int i=0; i<NTarget; i++)
   {
      switch ( In_Int[i+1] )
      {
         case HELM_VAR_IDX_PRES : Out[i] = Helm_Out[HELM_DT_PRES ]*Pres2Code;                    break;
         case HELM_VAR_IDX_EINT : Out[i] = Helm_Out[HELM_DT_ENER ]*sEint2Code*Dens_Code;         break;
         case HELM_VAR_IDX_ENTR : Out[i] = Helm_Out[HELM_DT_ENTR ]/kB_NA;                        break;
         case HELM_VAR_IDX_CSQR : Out[i] = SQR( Helm_Out[HELM_DT_SOUND] )*sEint2Code;            break;
         case HELM_VAR_IDX_TEMP : Out[i] = Temp_Kelv;                                            break;
         default                : Out[i] = NAN;                                                  break;
      }
   }

   if ( Mode == HELM_MODE_TEMP )    Out[NTarget] = Helm_Out[HELM_DT_ENER]*sEint2Code*Dens_Code;
   else                             Out[NTarget] = Temp_Kelv;

} // FUNCTION : EoS_General_Helmholtz



// =============================================
// III. Set EoS initialization functions
// =============================================

#ifdef __CUDACC__
#  define FUNC_SPACE __device__ static
#else
#  define FUNC_SPACE            static
#endif

FUNC_SPACE EoS_DE2P_t EoS_DensEint2Pres_Ptr = EoS_DensEint2Pres_Helmholtz;
FUNC_SPACE EoS_DP2E_t EoS_DensPres2Eint_Ptr = EoS_DensPres2Eint_Helmholtz;
FUNC_SPACE EoS_DP2C_t EoS_DensPres2CSqr_Ptr = EoS_DensPres2CSqr_Helmholtz;
FUNC_SPACE EoS_DE2T_t EoS_DensEint2Temp_Ptr = EoS_DensEint2Temp_Helmholtz;
FUNC_SPACE EoS_DT2P_t EoS_DensTemp2Pres_Ptr = EoS_DensTemp2Pres_Helmholtz;
FUNC_SPACE EoS_DE2S_t EoS_DensEint2Entr_Ptr = EoS_DensEint2Entr_Helmholtz;
FUNC_SPACE EoS_GENE_t EoS_General_Ptr       = EoS_General_Helmholtz;

//-----------------------------------------------------------------------------------------
// Function    :  EoS_SetCPU/GPUFunc_Helmholtz
// Description :  Return the function pointers of the CPU/GPU EoS routines
//
// Note        :  1. Invoked by EoS_Init_Helmholtz()
//                2. Must obtain the CPU and GPU function pointers by **separate** routines
//                   since CPU and GPU functions are compiled completely separately in GAMER
//                3. Call-by-reference
//
// Parameter   :  EoS_DensEint2Pres_CPU/GPUPtr : CPU/GPU function pointers to be set
//                EoS_DensPres2Eint_CPU/GPUPtr : ...
//                EoS_DensPres2CSqr_CPU/GPUPtr : ...
//                EoS_DensEint2Temp_CPU/GPUPtr : ...
//                EoS_DensTemp2Pres_CPU/GPUPtr : ...
//                EoS_DensEint2Entr_CPU/GPUPtr : ...
//                EoS_General_CPU/GPUPtr       : ...
//
// Return      :  EoS_DensEint2Pres_CPU/GPUPtr, EoS_DensPres2Eint_CPU/GPUPtr,
//                EoS_DensPres2CSqr_CPU/GPUPtr, EoS_DensEint2Temp_CPU/GPUPtr,
//                EoS_DensTemp2Pres_CPU/GPUPtr, EoS_DensEint2Entr_CPU/GPUPtr,
//                EoS_General_CPU/GPUPtr
//-----------------------------------------------------------------------------------------
#ifdef __CUDACC__
__host__
void EoS_SetGPUFunc_Helmholtz( EoS_DE2P_t &EoS_DensEint2Pres_GPUPtr,
                               EoS_DP2E_t &EoS_DensPres2Eint_GPUPtr,
                               EoS_DP2C_t &EoS_DensPres2CSqr_GPUPtr,
                               EoS_DE2T_t &EoS_DensEint2Temp_GPUPtr,
                               EoS_DT2P_t &EoS_DensTemp2Pres_GPUPtr,
                               EoS_DE2S_t &EoS_DensEint2Entr_GPUPtr,
                               EoS_GENE_t &EoS_General_GPUPtr )
{
   CUDA_CHECK_ERROR(  cudaMemcpyFromSymbol( &EoS_DensEint2Pres_GPUPtr, EoS_DensEint2Pres_Ptr, sizeof(EoS_DE2P_t) )  );
   CUDA_CHECK_ERROR(  cudaMemcpyFromSymbol( &EoS_DensPres2Eint_GPUPtr, EoS_DensPres2Eint_Ptr, sizeof(EoS_DP2E_t) )  );
   CUDA_CHECK_ERROR(  cudaMemcpyFromSymbol( &EoS_DensPres2CSqr_GPUPtr, EoS_DensPres2CSqr_Ptr, sizeof(EoS_DP2C_t) )  );
   CUDA_CHECK_ERROR(  cudaMemcpyFromSymbol( &EoS_DensEint2Temp_GPUPtr, EoS_DensEint2Temp_Ptr, sizeof(EoS_DE2T_t) )  );
   CUDA_CHECK_ERROR(  cudaMemcpyFromSymbol( &EoS_DensTemp2Pres_GPUPtr, EoS_DensTemp2Pres_Ptr, sizeof(EoS_DT2P_t) )  );
   CUDA_CHECK_ERROR(  cudaMemcpyFromSymbol( &EoS_DensEint2Entr_GPUPtr, EoS_DensEint2Entr_Ptr, sizeof(EoS_DE2S_t) )  );
   CUDA_CHECK_ERROR(  cudaMemcpyFromSymbol( &EoS_General_GPUPtr,       EoS_General_Ptr,       sizeof(EoS_GENE_t) )  );
}

#else // #ifdef __CUDACC__

void EoS_SetCPUFunc_Helmholtz( EoS_DE2P_t &EoS_DensEint2Pres_CPUPtr,
                               EoS_DP2E_t &EoS_DensPres2Eint_CPUPtr,
                               EoS_DP2C_t &EoS_DensPres2CSqr_CPUPtr,
                               EoS_DE2T_t &EoS_DensEint2Temp_CPUPtr,
                               EoS_DT2P_t &EoS_DensTemp2Pres_CPUPtr,
                               EoS_DE2S_t &EoS_DensEint2Entr_CPUPtr,
                               EoS_GENE_t &EoS_General_CPUPtr )
{
   EoS_DensEint2Pres_CPUPtr = EoS_DensEint2Pres_Ptr;
   EoS_DensPres2Eint_CPUPtr = EoS_DensPres2Eint_Ptr;
   EoS_DensPres2CSqr_CPUPtr = EoS_DensPres2CSqr_Ptr;
   EoS_DensEint2Temp_CPUPtr = EoS_DensEint2Temp_Ptr;
   EoS_DensTemp2Pres_CPUPtr = EoS_DensTemp2Pres_Ptr;
   EoS_DensEint2Entr_CPUPtr = EoS_DensEint2Entr_Ptr;
   EoS_General_CPUPtr       = EoS_General_Ptr;
}

#endif // #ifdef __CUDACC__ ... else ...



#ifndef __CUDACC__

// local function prototypes
void EoS_SetAuxArray_Helmholtz( double [], int [] );
void EoS_SetCPUFunc_Helmholtz( EoS_DE2P_t &, EoS_DP2E_t &, EoS_DP2C_t &, EoS_DE2T_t &, EoS_DT2P_t &, EoS_DE2S_t &, EoS_GENE_t & );
#ifdef GPU
void EoS_SetGPUFunc_Helmholtz( EoS_DE2P_t &, EoS_DP2E_t &, EoS_DP2C_t &, EoS_DE2T_t &, EoS_DT2P_t &, EoS_DE2S_t &, EoS_GENE_t & );
#endif

//-----------------------------------------------------------------------------------------
// Function    :  EoS_Init_Helmholtz
// Description :  Initialize EoS
//
// Note        :  1. Set auxiliary arrays by invoking EoS_SetAuxArray_*()
//                   --> It will be copied to GPU automatically in CUAPI_SetConstMemory()
//                2. Set the CPU/GPU EoS routines by invoking EoS_SetCPU/GPUFunc_*()
//                3. Invoked by EoS_Init()
//                   --> Enable it by linking to the function pointer "EoS_Init_Ptr"
//                4. Add "#ifndef __CUDACC__" since this routine is only useful on CPU
//
// Parameter   :  None
//
// Return      :  None
//-----------------------------------------------------------------------------------------
void EoS_Init_Helmholtz()
{

// check
// default maximum table size must be large enough
   if ( EOS_NTABLE_MAX < HELM_TABLE_NPTR )
      Aux_Error( ERROR_INFO, "EOS_NTABLE_MAX (%d) < HELM_TABLE_NPTR (%d) for the Helmholtz EoS !!\n",
                 EOS_NTABLE_MAX, HELM_TABLE_NPTR );

// must enable units
   if ( ! OPT__UNIT )
      Aux_Error( ERROR_INFO, "must enable OPT__UNIT for EOS_HELMHOLTZ !!\n" );


   Helm_eos_ReadTable( HELM_TABLE );

   h_EoS_Table[HELM_TAB_TABLE] = g_helmholtz_table;
   h_EoS_Table[HELM_TAB_DD   ] = g_helmholtz_dd;
   h_EoS_Table[HELM_TAB_DT   ] = g_helmholtz_dt;
   h_EoS_Table[HELM_TAB_DENS ] = g_helm_dens;
   h_EoS_Table[HELM_TAB_TEMP ] = g_helm_temp;

   EoS_SetAuxArray_Helmholtz( EoS_AuxArray_Flt, EoS_AuxArray_Int );
   EoS_SetCPUFunc_Helmholtz( EoS_DensEint2Pres_CPUPtr, EoS_DensPres2Eint_CPUPtr,
                             EoS_DensPres2CSqr_CPUPtr, EoS_DensEint2Temp_CPUPtr,
                             EoS_DensTemp2Pres_CPUPtr, EoS_DensEint2Entr_CPUPtr,
                             EoS_General_CPUPtr );
#  ifdef GPU
   EoS_SetGPUFunc_Helmholtz( EoS_DensEint2Pres_GPUPtr, EoS_DensPres2Eint_GPUPtr,
                             EoS_DensPres2CSqr_GPUPtr, EoS_DensEint2Temp_GPUPtr,
                             EoS_DensTemp2Pres_GPUPtr, EoS_DensEint2Entr_GPUPtr,
                             EoS_General_GPUPtr );
#  endif

#  ifdef GPU
   CUAPI_PassHelmholtzEoSTable2GPU();
#  endif

} // FUNCTION : EoS_Init_Helmholtz

#endif // #ifndef __CUDACC__



#endif // #if ( MODEL == HYDRO  &&  EOS == EOS_HELMHOLTZ )
