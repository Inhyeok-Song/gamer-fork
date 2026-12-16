#include "NuclearEoS.h"
#include "HelmholtzEoS.h"

#if ( MODEL == HYDRO  &&  EOS == EOS_NUCLEAR )
#ifdef HYBRID_EOS



GPU_DEVICE
int  Hybrid_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv, const double Ye,
                          const double SumY, const int Need, const double *Offset,
                          const double AuxArray_Flt[], const int AuxArray_Int[],
                          const void *const Table[EOS_NTABLE_MAX] );
GPU_DEVICE
void Hybrid_nuc_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv,
                              const double lr, const double lt, const double ye, const int Need,
                              const int nrho, const int ntemp, const int nye, const real *alltables,
                              const real *logrho, const real *logtemp, const real *yes,
                              const int IntScheme_Main );
GPU_DEVICE
void Hybrid_eos_Weight( double *Wgt, const double Dens_CGS, const double Temp_Kelv,
                        const double Dens_Stop, const double Temp_Stop,
                        const double Dens_LnI, const double Temp_LnI );
GPU_DEVICE static
int  Hybrid_eos_Tab( double *HybOut, double *Temp_Kelv, const double Dens_CGS, const double Var_In,
                     const double Ye, const double SumY, const int Need, const bool NeedWeight,
                     const real Temp_InitGuess, const int keymode, const double AuxArray_Flt[],
                     const int AuxArray_Int[], const void *const Table[EOS_NTABLE_MAX] );
GPU_DEVICE static
real Hybrid_eos_TabColumn( const real *TabV, const long *Corner, const real *Wgt, const long Stride_T, const int it );
GPU_DEVICE static
int  Hybrid_eos_Exact( double *HybOut, double *Temp_Kelv, const double Dens_CGS, const double Var_In,
                       const double Ye, const double SumY, const int Need, const real Temp_InitGuess,
                       const int keymode, const double AuxArray_Flt[], const int AuxArray_Int[],
                       const void *const Table[EOS_NTABLE_MAX], const real rfeps );
GPU_DEVICE static
void Hybrid_eos_Offset( double *Offset, const double Ye, const double SumY, const double *Table,
                        const int NYe, const int NSumY, const double Ye0, const double dYe,
                        const double SumY0, const double dSumY );
GPU_DEVICE static
void CatmullRom_Weight( const double t, double *u, double *du );



#ifdef __CUDACC__

#include "../Helmholtz/HelmholtzEoS.cu"

GPU_DEVICE static
void nuc_eos_C_cubinterp_some( const real x, const real y, const real z,
                               const int *TargetIdx, real *output_vars, const real *alltables,
                               const int nx, const int ny, const int nz, const int nvars,
                               const real *xt, const real *yt, const real *zt );

GPU_DEVICE static
void nuc_eos_C_linterp_some( const real x, const real y, const real z,
                             const int *TargetIdx, real *output_vars, const real *alltables,
                             const int nx, const int ny, const int nz, const int nvars,
                             const real *xt, const real *yt, const real *zt );

#else

void nuc_eos_C_short( real *Out, const real *In,
                      const int NTarget, const int *TargetIdx,
                      const real energy_shift, real Temp_InitGuess,
                      const int nrho, const int ntoreps, const int nye,
                      const int nrho_Aux, const int nmode_Aux, const int nye_Aux,
                      const real *alltables, const real *alltables_Aux,
                      const real *logrho, const real *logtoreps, const real *yes,
                      const real *logrho_Aux, const real *mode_Aux, const real *yes_Aux,
                      const int IntScheme_Aux, const int IntScheme_Main,
                      const int keymode, int *keyerr, const real rfeps );

void Helm_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv, const double Ye,
                        const real abar, const real zbar, const int imax, const int jmax,
                        const double *helmholtz_table, const double *helmholtz_dd, const double *helmholtz_dt,
                        const double *helm_dens, const double *helm_temp );

void nuc_eos_C_cubinterp_some( const real x, const real y, const real z,
                               const int *TargetIdx, real *output_vars, const real *alltables,
                               const int nx, const int ny, const int nz, const int nvars,
                               const real *xt, const real *yt, const real *zt );

void nuc_eos_C_linterp_some( const real x, const real y, const real z,
                             const int *TargetIdx, real *output_vars, const real *alltables,
                             const int nx, const int ny, const int nz, const int nvars,
                             const real *xt, const real *yt, const real *zt );

#endif // #ifdef __CUDACC__ ... else ...




/********************************************************
Free-energy blend of the Helmholtz and nuclear EoSs

   f(rho,T) = W(rho,T)*f_H'(rho,T) + [1-W(rho,T)]*f_N(rho,T),   f = e - T*s (per unit mass)

1. f_H' = f_H + Offset_E - T*Offset_S
   --> Offset_E/S(Ye, SumY) shift the zero points of the internal energy and entropy of the
       Helmholtz EoS to those of the nuclear EoS; they do not change the pressure of the Helmholtz EoS
   --> Fitted in Hybrid_eos_Init() and stored in the table NUC_TABLE_HYB_OFF
2. W = [1-S(x_rho)]*[1-S(x_T)], S(x) = 6x^5 - 15x^4 + 10x^3,
   x_rho = ln(rho/HELM_DENS_STOP)/ln(HELM_DENS_TRANS/HELM_DENS_STOP),
   x_T   = ln(T  /HELM_TEMP_STOP)/ln(HELM_TEMP_TRANS/HELM_TEMP_STOP), both clamped to [0,1]
   --> W = 1 (pure Helmholtz) when rho <= HELM_DENS_STOP  and T <= HELM_TEMP_STOP
       W = 0 (pure nuclear)   when rho >= HELM_DENS_TRANS or  T >= HELM_TEMP_TRANS
3. All thermodynamic variables are derived from f, so the blend is thermodynamically consistent
   --> e.g., the pressure includes the extra term rho^2*dW/drho*(f_H'-f_N)
********************************************************/



//-----------------------------------------------------------------------------------------------
// Function    :  Hybrid_eos
// Description :  Function to find thermodynamic variables of the hybrid EoS (nuclear + Helmholtz)
//                below the transition density HELM_DENS_TRANS
//
// Note        :  1. It will strictly return values in cgs or MeV
//                2. Four modes are supported
//                   --> Energy      mode (0)
//                       Temperature mode (1)
//                       Entropy     mode (2)
//                       Pressure    mode (3)
//                3. Out[] must have the size of at least NTarget+1:
//                   --> Out[NTarget] stores the temperature in MeV
//                4. Thermodynamic variables of the free-energy blend (see Hybrid_eos_DensTemp()) are
//                   (1) interpolated from the blend table built by Hybrid_eos_Init() (see Hybrid_eos_Tab())
//                   (2) taken from the nuclear EoS alone (nuc_eos_C_short()) above the blend table in
//                       temperature, where W = 0
//                   (3) evaluated directly otherwise (see Hybrid_eos_Exact())
//                   --> The internal energy is on the zero point of the nuclear EoS table, including
//                       the energy shift of the table
//                5. Other variables (e.g., chemical potentials and mass fractions) are taken from
//                   the nuclear EoS table if possible
//                   --> Mass fractions of free neutrons, protons, and alpha particles are multiplied by (1-W)
//                       since the composition of the Helmholtz EoS is given by Abar alone
//
// Parameter   :  Out            : Output array
//                In             : Input array
//                                 --> In[0] = mass density        ( rho) in g/cm^3
//                                     In[1] = internal energy     ( eps) in cm^2/s^2   (keymode = 0/NUC_MODE_ENGY)
//                                           = Temperature         (temp) in MeV        (keymode = 1/NUC_MODE_TEMP)
//                                           = entropy             (entr) in kB/baryon  (keymode = 2/NUC_MODE_ENTR)
//                                           = pressure            (pres) in dyne/cm^2  (keymode = 3/NUC_MODE_PRES)
//                                     In[2] = Ye                  (  Ye) dimensionless
//                                     In[3] = SumY = 1/Abar       (SumY) dimensionless
//                NTarget        : Number of thermodynamic variables retrieved from the nuclear EoS table
//                TargetIdx      : Indices of thermodynamic variables to be returned
//                Temp_InitGuess : Initial guess of temperature in MeV (NULL_REAL -> 1e9 K)
//                AuxArray_*     : Auxiliary arrays (see EoS_SetAuxArray_Nuclear())
//                Table          : EoS tables
//                keymode        : Which mode we will use
//                keyerr         : Output error
//                                 --> 201 : the temperature iteration does not converge
//                                     202 : the state lies outside the tables
//                                     203 : unsupported output variable outside the nuclear EoS table
//                                     204 : invalid input
//                rfeps          : Tolerance for the Newton-Raphson iteration
//
// Return      :  Out[]
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
void Hybrid_eos( real *Out, const real *In, const int NTarget, const int *TargetIdx,
                 const real Temp_InitGuess, const double AuxArray_Flt[], const int AuxArray_Int[],
                 const void *const Table[EOS_NTABLE_MAX], const int keymode, int *keyerr, const real rfeps )
{

   *keyerr = 0;

   const double Kelvin2MeV = AuxArray_Flt[NUC_AUX_KELVIN2MEV];
   const int    NRho       = AuxArray_Int[NUC_AUX_NRHO      ];
   const int    NTemp      = AuxArray_Int[NUC_AUX_NTORE     ];
   const int    NYe        = AuxArray_Int[NUC_AUX_NYE       ];
   const int    Int_Main   = AuxArray_Int[NUC_AUX_INT_MAIN  ];
   const real  *alltables  = (real*)Table[NUC_TAB_ALL ];
   const real  *logrho     = (real*)Table[NUC_TAB_RHO ];
   const real  *logtemp    = (real*)Table[NUC_TAB_TORE];
   const real  *yes        = (real*)Table[NUC_TAB_YE  ];

   const double Dens_CGS   = In[0];
   const double Var_In     = In[1];
   const double Ye         = In[2];
   const double SumY       = In[3];

   double HybOut[HYB_DT_NOUT];
   double Temp_Kelv;


// check the input (also catch NaN)
// --> Ye must lie within the nuclear EoS table since the nuclear EoS contributes wherever W < 1
   if (  !( Dens_CGS > 0.0 )  ||  !( SumY > 0.0 )  ||  Var_In != Var_In  ||
         !( Ye >= (double)yes[0] )  ||  !( Ye <= (double)yes[NYe-1] )  )
   {
      *keyerr = 204;
      return;
   }


// outputs required by the target variables
// --> skip the pressure, sound speed, and nuclear EoS table lookup if they are not requested
   int  Need      = ( keymode == NUC_MODE_PRES ) ? HYB_NEED_PRES : 0;
   bool NeedTable = false;

   for (int i=0; i<NTarget; i++)
   {
      switch ( TargetIdx[i] )
      {
         case NUC_VAR_IDX_PRES :  Need |= HYB_NEED_PRES;  break;
         case NUC_VAR_IDX_CSQR :  Need |= HYB_NEED_CSQR;  break;
         case NUC_VAR_IDX_EORT :
         case NUC_VAR_IDX_ENTR :                          break;
         default               :  NeedTable = true;       break;
      }
   }


// 1. blend table
   int TabStatus = Hybrid_eos_Tab( HybOut, &Temp_Kelv, Dens_CGS, Var_In, Ye, SumY, Need, NeedTable, Temp_InitGuess,
                                   keymode, AuxArray_Flt, AuxArray_Int, Table );


// 2. nuclear EoS alone above the blend table in temperature (W = 0 there)
   if ( TabStatus == HYB_TAB_STATUS_NUC )
   {
      int TableIdx_Aux;

      switch ( keymode )
      {
         case NUC_MODE_ENTR : TableIdx_Aux = NUC_TAB_ENTR_MODE;  break;
         case NUC_MODE_PRES : TableIdx_Aux = NUC_TAB_PRES_MODE;  break;
         default            : TableIdx_Aux = NUC_TAB_EORT_MODE;  break;
      }

      nuc_eos_C_short( Out, In, NTarget, TargetIdx,
                       (real)AuxArray_Flt[NUC_AUX_ESHIFT], Temp_InitGuess, NRho, NTemp, NYe,
                       AuxArray_Int[NUC_AUX_NRHO_MODE], AuxArray_Int[NUC_AUX_NMODE], AuxArray_Int[NUC_AUX_NYE_MODE],
                       alltables, (real*)Table[NUC_TAB_ALL_MODE], logrho, logtemp, yes,
                       (real*)Table[NUC_TAB_RHO_MODE], (real*)Table[TableIdx_Aux], (real*)Table[NUC_TAB_YE_MODE],
                       AuxArray_Int[NUC_AUX_INT_AUX], Int_Main, keymode, keyerr, rfeps );
      return;
   }


// 3. free-energy blend evaluated directly otherwise
   if ( TabStatus == HYB_TAB_STATUS_EXACT )
   {
      *keyerr = Hybrid_eos_Exact( HybOut, &Temp_Kelv, Dens_CGS, Var_In, Ye, SumY, Need, Temp_InitGuess,
                                  keymode, AuxArray_Flt, AuxArray_Int, Table, rfeps );

      if ( *keyerr )    return;
   }


   const double Temp_MeV = Temp_Kelv * Kelvin2MeV;
   const double W        = HybOut[HYB_DT_WEIGHT];
   const double Abar_H   = 1.0 / SumY;
   const real   lr       = LOG10( (real)Dens_CGS );
   const real   lt       = LOG10( (real)Temp_MeV );
   const bool   InTable  = (  ( lr > logrho [0]  &&  lr < logrho [NRho -1] )  &&
                              ( lt > logtemp[0]  &&  lt < logtemp[NTemp-1] )  &&
                              ( (real)Ye > yes[0]  &&  (real)Ye < yes[NYe-1] )  );


// calculate other variables from nuclear eos table, if possible
// --> only required for variables other than pressure, energy, entropy, and sound speed
   if ( InTable  &&  NeedTable )
   {
      if ( Int_Main == NUC_INT_LINEAR )
      {
         nuc_eos_C_linterp_some( lr, lt, (real)Ye, TargetIdx, Out, alltables,
                                 NRho, NTemp, NYe, NTarget, logrho, logtemp, yes );
      }

      else
      {
         nuc_eos_C_cubinterp_some( lr, lt, (real)Ye, TargetIdx, Out, alltables,
                                   NRho, NTemp, NYe, NTarget, logrho, logtemp, yes );
      }
   }


// output variables
   for (int i=0; i<NTarget; i++)
   {
      switch ( TargetIdx[i] )
      {
         case NUC_VAR_IDX_PRES :
            Out[i] = HybOut[HYB_DT_PRES];
            break;

         case NUC_VAR_IDX_EORT :
            Out[i] = HybOut[HYB_DT_ENER];
            break;

         case NUC_VAR_IDX_ENTR :
            Out[i] = HybOut[HYB_DT_ENTR] / Const_kB_NA;
            break;

         case NUC_VAR_IDX_CSQR :
            Out[i] = HybOut[HYB_DT_CSQR];
            break;

//       no free nucleons and alpha particles in the Helmholtz EoS
         case NUC_VAR_IDX_XN :
         case NUC_VAR_IDX_XP :
         case NUC_VAR_IDX_XA :
            Out[i] = ( InTable ) ? (1.0-W)*Out[i] : 0.0;
            break;

         case NUC_VAR_IDX_XH :
            Out[i] = ( InTable ) ? W + (1.0-W)*Out[i] : 1.0;
            break;

         case NUC_VAR_IDX_ABAR :
            Out[i] = ( InTable ) ? W*Abar_H + (1.0-W)*Out[i] : Abar_H;
            break;

         case NUC_VAR_IDX_ZBAR :
            Out[i] = ( InTable ) ? W*Abar_H*Ye + (1.0-W)*Out[i] : Abar_H*Ye;
            break;

//       unsupported output variables
         default :
            if ( !InTable )   {  *keyerr = 203;  return;  }
      }
   }


// store the temperature in Out[NTarget]
   Out[NTarget] = Temp_MeV;

} // FUNCTION : Hybrid_eos



//-----------------------------------------------------------------------------------------------
// Function    :  Hybrid_eos_Tab
// Description :  Find the thermodynamic variables of the hybrid EoS from the blend table built by
//                Hybrid_eos_Init()
//
// Note        :  1. Multilinear interpolation in log10(rho), log10(T), Ye, and SumY
//                   --> Nodes in density and temperature are those of the nuclear EoS table refined by HYB_TAB_REFINE
//                   --> Interpolate log10(P), e, s, and c_s^2
//                       --> Not log10(e), which is far from linear in Ye and SumY at low temperature
//                           (the blend pressure is sensitive to the energy through the density derivative of W)
//                2. Interpolated variables are linear in log10(T) within a temperature cell
//                   --> The temperature for a given energy, entropy, or pressure is found exactly by
//                       locating the cell (starting from the initial guess) and solving a linear equation
//                3. Derivatives are not computed and are set to NAN
//
// Parameter   :  HybOut         : Output array with the size of HYB_DT_NOUT (see Hybrid_eos_DensTemp())
//                Temp_Kelv      : Output temperature (K)
//                Dens_CGS       : Mass density (g/cm^3)
//                Var_In         : Internal energy (erg/g), temperature (MeV), entropy (kB/baryon), or
//                                 pressure (dyne/cm^2) depending on keymode
//                Ye             : Electron fraction
//                SumY           : 1/Abar
//                Need           : Optional outputs (HYB_NEED_* in NuclearEoS.h)
//                NeedWeight     : Compute the weight of the Helmholtz EoS
//                Temp_InitGuess : Initial guess of temperature in MeV (NULL_REAL -> none)
//                keymode        : Which mode we will use
//                AuxArray_*     : Auxiliary arrays (see EoS_SetAuxArray_Nuclear())
//                Table          : EoS tables
//
// Return      :  HybOut[], Temp_Kelv, status: HYB_TAB_STATUS_DONE  : done
//                                             HYB_TAB_STATUS_NUC   : the temperature lies above the table
//                                             HYB_TAB_STATUS_EXACT : the state lies outside the table otherwise
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
int Hybrid_eos_Tab( double *HybOut, double *Temp_Kelv, const double Dens_CGS, const double Var_In,
                    const double Ye, const double SumY, const int Need, const bool NeedWeight,
                    const real Temp_InitGuess, const int keymode, const double AuxArray_Flt[],
                    const int AuxArray_Int[], const void *const Table[EOS_NTABLE_MAX] )
{

   const int    NR      = AuxArray_Int[NUC_AUX_TAB_NRHO  ];
   const int    NT      = AuxArray_Int[NUC_AUX_TAB_NTEMP ];
   const int    NY      = AuxArray_Int[NUC_AUX_OFF_NYE   ];
   const int    NS      = AuxArray_Int[NUC_AUX_OFF_NSUMY ];
   const int    NRho    = AuxArray_Int[NUC_AUX_NRHO      ];
   const int    NTemp   = AuxArray_Int[NUC_AUX_NTORE     ];
   const real  *Tab     = (real*)Table[NUC_TABLE_HYB_TAB];
   const real  *logrho  = (real*)Table[NUC_TAB_RHO ];
   const real  *logtemp = (real*)Table[NUC_TAB_TORE];

   if ( NR < 2  ||  NT < 2 )  return HYB_TAB_STATUS_EXACT;


// 1. cell in density, Ye, and SumY
// --> equidistant (!!!) table as the nuclear EoS table
   const double dlr = (double)( logrho [NRho -1] - logrho [0] ) / (double)( (NRho -1)*HYB_TAB_REFINE );
   const double dlt = (double)( logtemp[NTemp-1] - logtemp[0] ) / (double)( (NTemp-1)*HYB_TAB_REFINE );
   const double xr  = ( log10(Dens_CGS) - (double)logrho[0] ) / dlr;
   const double xy  = ( Ye   - AuxArray_Flt[NUC_AUX_OFF_YE0  ] ) / AuxArray_Flt[NUC_AUX_OFF_DYE  ];
   const double xs  = ( SumY - AuxArray_Flt[NUC_AUX_OFF_SUMY0] ) / AuxArray_Flt[NUC_AUX_OFF_DSUMY];

   if (  !( xr >= 0.0  &&  xr <= (double)(NR-1) )  ||
         !( xy >= 0.0  &&  xy <= (double)(NY-1) )  ||
         !( xs >= 0.0  &&  xs <= (double)(NS-1) )  )
      return HYB_TAB_STATUS_EXACT;

   const int  ir   = MIN( (int)xr, NR-2 );
   const int  iy   = MIN( (int)xy, NY-2 );
   const int  is   = MIN( (int)xs, NS-2 );
   const real fr   = (real)( xr - ir );
   const real fy   = (real)( xy - iy );
   const real fs   = (real)( xs - is );
   const long sT   = (long)NR;
   const long sY   = sT*NT;
   const long sS   = sY*NY;
   const long sV   = sS*NS;
   const real *Tab0 = Tab + ir + iy*sY + is*sS;

   long Corner[8];
   real Wgt[8];

   for (int c=0; c<8; c++)
   {
      const int cr = ( c      ) & 1;
      const int cy = ( c >> 1 ) & 1;
      const int cs = ( c >> 2 ) & 1;

      Corner[c] = cr + cy*sY + cs*sS;
      Wgt   [c] = ( (cr) ? fr : (real)1.0-fr )*( (cy) ? fy : (real)1.0-fy )*( (cs) ? fs : (real)1.0-fs );
   }


// 2. temperature cell
   int    it;
   double ft;

   if ( keymode == NUC_MODE_TEMP )
   {
      const double xt = ( log10(Var_In) - (double)logtemp[0] ) / dlt;

      if ( !( xt >= 0.0 ) )            return HYB_TAB_STATUS_EXACT;
      if (    xt >= (double)(NT-1) )   return HYB_TAB_STATUS_NUC;

      it = MIN( (int)xt, NT-2 );
      ft = xt - it;
   }

   else
   {
      int    v;
      double Target;

      switch ( keymode )
      {
         case NUC_MODE_ENGY :
            v      = HYB_TAB_ENER;
            Target = Var_In;
            break;

         case NUC_MODE_PRES :
            if ( !( Var_In > 0.0 ) )            return HYB_TAB_STATUS_EXACT;
            v      = HYB_TAB_PRES;
            Target = log10( Var_In );
            break;

         case NUC_MODE_ENTR :
            v      = HYB_TAB_ENTR;
            Target = Var_In;
            break;

         default :
            return HYB_TAB_STATUS_EXACT;
      }

      const real *TabV = Tab0 + v*sV;
      int    lo     = 0;
      int    hi     = NT-1;
      double Val_Lo = Hybrid_eos_TabColumn( TabV, Corner, Wgt, sT, lo );
      double Val_Hi = Hybrid_eos_TabColumn( TabV, Corner, Wgt, sT, hi );

//    the temperature lies above or below the table
      if (    Target >  Val_Hi   )   return HYB_TAB_STATUS_NUC;
      if ( !( Target >= Val_Lo ) )   return HYB_TAB_STATUS_EXACT;

//    check the cell of the initial guess first
      if ( Temp_InitGuess != NULL_REAL  &&  Temp_InitGuess > (real)0.0 )
      {
         const int    ig  = MAX(  0, MIN( (int)( ( log10((double)Temp_InitGuess) - (double)logtemp[0] )/dlt ), NT-2 )  );
         const double Val = Hybrid_eos_TabColumn( TabV, Corner, Wgt, sT, ig );

         if ( Val <= Target )
         {
            const double Val_p1 = Hybrid_eos_TabColumn( TabV, Corner, Wgt, sT, ig+1 );

            lo     = ig;
            Val_Lo = Val;

            if ( Target <= Val_p1 )
            {
               hi     = ig + 1;
               Val_Hi = Val_p1;
            }

            else
            {
               lo     = ig + 1;
               Val_Lo = Val_p1;
            }
         }

         else
         {
            hi     = ig;
            Val_Hi = Val;
         }
      } // if ( Temp_InitGuess != NULL_REAL  &&  Temp_InitGuess > (real)0.0 )

//    bisection with Val_Lo <= Target <= Val_Hi
//    --> always ends in a cell containing the target even if the variable is not monotonic in temperature
      while ( hi - lo > 1 )
      {
         const int    mid = ( lo + hi )/2;
         const double Val = Hybrid_eos_TabColumn( TabV, Corner, Wgt, sT, mid );

         if ( Val <= Target )   {  lo = mid;  Val_Lo = Val;  }
         else                   {  hi = mid;  Val_Hi = Val;  }
      }

      it = lo;
      ft = ( Val_Hi > Val_Lo ) ? ( Target - Val_Lo )/( Val_Hi - Val_Lo ) : 0.0;
   } // if ( keymode == NUC_MODE_TEMP ) ... else ...

   *Temp_Kelv = pow(  10.0, (double)logtemp[0] + ( it + ft )*dlt  ) * AuxArray_Flt[NUC_AUX_MEV2KELVIN];


// 3. interpolate the variables
   const real ft_r = (real)ft;
   real Val[HYB_TAB_NVAR];

   for (int v=0; v<HYB_TAB_NVAR; v++)
   {
      if (  ( v == HYB_TAB_PRES  &&  !( Need & HYB_NEED_ALL  ) )  ||
            ( v == HYB_TAB_CSQR  &&  !( Need & HYB_NEED_CSQR ) )  )
         continue;

      const real *TabV = Tab0 + v*sV;

      Val[v] = ( (real)1.0 - ft_r )*Hybrid_eos_TabColumn( TabV, Corner, Wgt, sT, it   )
             +               ft_r  *Hybrid_eos_TabColumn( TabV, Corner, Wgt, sT, it+1 );
   }

   HybOut[HYB_DT_ENER] = (double)Val[HYB_TAB_ENER];
   HybOut[HYB_DT_ENTR] = (double)Val[HYB_TAB_ENTR]*Const_kB_NA;
   HybOut[HYB_DT_PRES] = ( Need & HYB_NEED_ALL  ) ? pow( 10.0, (double)Val[HYB_TAB_PRES] ) : NAN;
   HybOut[HYB_DT_CSQR] = ( Need & HYB_NEED_CSQR ) ? (double)Val[HYB_TAB_CSQR]              : NAN;
   HybOut[HYB_DT_DPDT] = NAN;
   HybOut[HYB_DT_DEDT] = NAN;
   HybOut[HYB_DT_DSDT] = NAN;
   HybOut[HYB_DT_DPDD] = NAN;

// weight of the Helmholtz EoS for the mass fractions
   if ( NeedWeight )
   {
      double Wgt_Helm[6];

      Hybrid_eos_Weight( Wgt_Helm, Dens_CGS, *Temp_Kelv,
                         AuxArray_Flt[NUC_AUX_DENS_STOP], AuxArray_Flt[NUC_AUX_TEMP_STOP]*AuxArray_Flt[NUC_AUX_MEV2KELVIN],
                         AuxArray_Flt[NUC_AUX_DENS_LNI ], AuxArray_Flt[NUC_AUX_TEMP_LNI ] );

      HybOut[HYB_DT_WEIGHT] = Wgt_Helm[0];
   }

   else
      HybOut[HYB_DT_WEIGHT] = NAN;

   return HYB_TAB_STATUS_DONE;

} // FUNCTION : Hybrid_eos_Tab



//-----------------------------------------------------------------------------------------------
// Function    :  Hybrid_eos_TabColumn
// Description :  Trilinear interpolation of the blend table in density, Ye, and SumY at a given
//                temperature node
//
// Note        :  1. Invoked by Hybrid_eos_Tab()
//                   --> The corners and weights are computed there once and reused for all temperature nodes
//
// Parameter   :  TabV     : Blend table of a given variable shifted to the cell in density, Ye, and SumY
//                Corner   : Offsets of the eight corners of the cell
//                Wgt      : Interpolation weights of the eight corners
//                Stride_T : Stride of the temperature index
//                it       : Temperature index
//
// Return      :  Interpolated value
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
real Hybrid_eos_TabColumn( const real *TabV, const long *Corner, const real *Wgt, const long Stride_T, const int it )
{

   const real *TabT = TabV + it*Stride_T;
   real Val = (real)0.0;

   for (int c=0; c<8; c++)    Val += Wgt[c]*TabT[ Corner[c] ];

   return Val;

} // FUNCTION : Hybrid_eos_TabColumn



//-----------------------------------------------------------------------------------------------
// Function    :  Hybrid_eos_Exact
// Description :  Find the thermodynamic variables of the hybrid EoS by evaluating the free-energy blend
//                directly (see Hybrid_eos_DensTemp())
//
// Note        :  1. Invoked by Hybrid_eos() for the states outside the blend table
//                2. The temperature is found by a safeguarded Newton-Raphson iteration in log10(T)
//                   (see Helm_eos_FindTemp())
//
// Parameter   :  HybOut         : Output array with the size of HYB_DT_NOUT (see Hybrid_eos_DensTemp())
//                Temp_Kelv      : Output temperature (K)
//                Dens_CGS       : Mass density (g/cm^3)
//                Var_In         : Internal energy (erg/g), temperature (MeV), entropy (kB/baryon), or
//                                 pressure (dyne/cm^2) depending on keymode
//                Ye             : Electron fraction
//                SumY           : 1/Abar
//                Need           : Optional outputs (HYB_NEED_* in NuclearEoS.h)
//                Temp_InitGuess : Initial guess of temperature in MeV (NULL_REAL -> 1e9 K)
//                keymode        : Which mode we will use
//                AuxArray_*     : Auxiliary arrays (see EoS_SetAuxArray_Nuclear())
//                Table          : EoS tables
//                rfeps          : Tolerance for the Newton-Raphson iteration
//
// Return      :  HybOut[], Temp_Kelv, error code (0 = no error; see Hybrid_eos() otherwise)
//-----------------------------------------------------------------------------------------------
GPU_DEVICE static
int Hybrid_eos_Exact( double *HybOut, double *Temp_Kelv, const double Dens_CGS, const double Var_In,
                      const double Ye, const double SumY, const int Need, const real Temp_InitGuess,
                      const int keymode, const double AuxArray_Flt[], const int AuxArray_Int[],
                      const void *const Table[EOS_NTABLE_MAX], const real rfeps )
{

   const double MeV2Kelvin = AuxArray_Flt[NUC_AUX_MEV2KELVIN];
   const int    NTemp      = AuxArray_Int[NUC_AUX_NTORE     ];
   const real  *logtemp    = (real*)Table[NUC_TAB_TORE];
   const double ln10       = 2.302585092994046;

   int Err;


// energy and entropy offsets of the Helmholtz EoS, which depend on composition only
   double Offset[HYB_OFF_NVAR];

   Hybrid_eos_Offset( Offset, Ye, SumY, (double*)Table[NUC_TABLE_HYB_OFF],
                      AuxArray_Int[NUC_AUX_OFF_NYE], AuxArray_Int[NUC_AUX_OFF_NSUMY],
                      AuxArray_Flt[NUC_AUX_OFF_YE0], AuxArray_Flt[NUC_AUX_OFF_DYE],
                      AuxArray_Flt[NUC_AUX_OFF_SUMY0], AuxArray_Flt[NUC_AUX_OFF_DSUMY] );


// 1. temperature mode
   if ( keymode == NUC_MODE_TEMP )
   {
      *Temp_Kelv = Var_In * MeV2Kelvin;
      Err        = Hybrid_eos_DensTemp( HybOut, Dens_CGS, *Temp_Kelv, Ye, SumY, Need, Offset,
                                        AuxArray_Flt, AuxArray_Int, Table );

      if ( Err )
      {
         return 202;
      }
   }


// 2. energy, entropy, and pressure modes
   else
   {
      double Var;

      switch ( keymode )
      {
         case NUC_MODE_ENGY : Var = Var_In;                break;
         case NUC_MODE_PRES : Var = Var_In;                break;
         case NUC_MODE_ENTR : Var = Var_In * Const_kB_NA;  break;
         default            : return 204;
      }

      if (  keymode == NUC_MODE_PRES  &&  !( Var > 0.0 )  )
      {
         return 204;
      }

//    temperature range: Helmholtz EoS table and the upper end of the nuclear EoS table
      const int    MaxIter  = 100;
      const double dlT_Min  = 1.0e-14;
      const double lTemp_Lo = Const_tlo;
      const double lTemp_Hi = fmin(  Const_thi, (double)logtemp[NTemp-1] + log10( MeV2Kelvin )  );

      double lTemp      = ( Temp_InitGuess != NULL_REAL  &&  Temp_InitGuess > (real)0.0 ) ?
                          log10( (double)Temp_InitGuess*MeV2Kelvin ) : 9.0;
      double lo         = lTemp_Lo;
      double hi         = lTemp_Hi;
      double lTemp_Eval = NULL_REAL;
      bool   Converged  = false;

      lTemp = fmin(  fmax( lTemp, lTemp_Lo ), lTemp_Hi  );

//    safeguarded Newton-Raphson iteration
      for (int it=0; it<MaxIter; it++)
      {
         const double Temp = pow( 10.0, lTemp );
         double res, dres_dlT;

         Err = Hybrid_eos_DensTemp( HybOut, Dens_CGS, Temp, Ye, SumY, Need, Offset, AuxArray_Flt, AuxArray_Int, Table );

//       the state lies above the nuclear EoS table --> lower the temperature
         if ( Err )
         {
            hi         = lTemp;
            lTemp      = 0.5*( lo + hi );
            lTemp_Eval = NULL_REAL;

            if ( hi - lo < dlT_Min )   break;
            else                       continue;
         }

         lTemp_Eval = lTemp;

//       residuals in energy, log10(pressure), and entropy and their derivatives with respect to log10(T)
//       --> use the energy itself since the shifted energy may be negative for the Helmholtz EoS
         switch ( keymode )
         {
            case NUC_MODE_ENGY :
               res       = HybOut[HYB_DT_ENER] - Var;
               dres_dlT  = HybOut[HYB_DT_DEDT]*Temp*ln10;
               Converged = ( fabs(res) < rfeps*fabs(Var) );
               break;

            case NUC_MODE_PRES :
               res       = log10( HybOut[HYB_DT_PRES]/Var );
               dres_dlT  = HybOut[HYB_DT_DPDT]*Temp/HybOut[HYB_DT_PRES];
               Converged = ( fabs(res) < rfeps/ln10 );
               break;

            default : // NUC_MODE_ENTR
               res       = HybOut[HYB_DT_ENTR] - Var;
               dres_dlT  = HybOut[HYB_DT_DSDT]*Temp*ln10;
               Converged = ( fabs(res) < rfeps*fabs(Var) );
               break;
         }

         if ( Converged )  break;

//       update the bracket and stop if it collapses (e.g., the target lies outside the table)
         if ( res > 0.0 )  hi = lTemp;
         else              lo = lTemp;

         if ( hi - lo < dlT_Min )   break;

//       Newton step or bisection if the step leaves the bracket (also catch NaN)
         const double lTemp_New = lTemp - res/dres_dlT;

         lTemp = (  lTemp_New > lo  &&  lTemp_New < hi  ) ? lTemp_New : 0.5*( lo + hi );
      } // for (int it=0; it<MaxIter; it++)

//    the bracket may collapse when the root is found to machine precision
//    --> accept it unless it lies at the ends of the temperature range
      if ( lTemp_Eval == NULL_REAL )
      {
         return 202;
      }

      if ( !Converged )
      {
         if (  hi - lo >= dlT_Min  ||  lTemp_Eval - lTemp_Lo < 2.0*dlT_Min  ||  lTemp_Hi - lTemp_Eval < 2.0*dlT_Min  )
         {
            return 201;
         }
      }

      *Temp_Kelv = pow( 10.0, lTemp_Eval );
   } // if ( keymode == NUC_MODE_TEMP ) ... else ...

   return 0;

} // FUNCTION : Hybrid_eos_Exact



//-----------------------------------------------------------------------------------------------
// Function    :  Hybrid_eos_DensTemp
// Description :  Thermodynamic variables of the hybrid EoS at a given density and temperature
//
// Note        :  1. Free-energy blend of the Helmholtz and nuclear EoSs (see the note at the beginning of this file)
//                2. Input and output are in cgs and Kelvin
//                   --> Internal energy includes the energy shift of the nuclear EoS table
//                3. The nuclear EoS is not evaluated where W = 1, and the Helmholtz EoS is not
//                   evaluated where W = 0
//                4. The Helmholtz EoS alone (W = 1) is used below the nuclear EoS table in density or temperature
//                5. Sound speed squared = mix of those of the two EoSs + correction from the blend
//                   --> Reduces to the value of the nuclear EoS table at W = 0
//                6. Internal energy, entropy, and their temperature derivatives are always computed
//                   --> Pressure and its temperature derivative are computed only if (Need & HYB_NEED_PRES)
//                       Sound speed squared and d(pressure)/d(density) only if (Need & HYB_NEED_CSQR)
//                   --> The variables not computed may be set to NAN
//
// Parameter   :  Out          : Output array with the size of HYB_DT_NOUT (see HYB_DT_* in NuclearEoS.h)
//                Dens_CGS     : Mass density  (g/cm^3)
//                Temp_Kelv    : Temperature   (K)
//                Ye           : Electron fraction
//                SumY         : 1/Abar
//                Need         : Optional outputs (HYB_NEED_* in NuclearEoS.h)
//                Offset       : Energy and entropy offsets of the Helmholtz EoS (see Hybrid_eos_Offset())
//                               --> Computed here if NULL
//                AuxArray_*   : Auxiliary arrays (see EoS_SetAuxArray_Nuclear())
//                Table        : EoS tables
//
// Return      :  Out[], error code (0 = no error, 1 = the state lies above the nuclear EoS table)
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
int Hybrid_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv, const double Ye,
                         const double SumY, const int Need, const double *Offset,
                         const double AuxArray_Flt[], const int AuxArray_Int[],
                         const void *const Table[EOS_NTABLE_MAX] )
{

   const double Kelvin2MeV = AuxArray_Flt[NUC_AUX_KELVIN2MEV];
   const double MeV2Kelvin = AuxArray_Flt[NUC_AUX_MEV2KELVIN];
   const double Dens_Stop  = AuxArray_Flt[NUC_AUX_DENS_STOP ];
   const double Temp_Stop  = AuxArray_Flt[NUC_AUX_TEMP_STOP ] * MeV2Kelvin;
   const double Dens_LnI   = AuxArray_Flt[NUC_AUX_DENS_LNI  ];
   const double Temp_LnI   = AuxArray_Flt[NUC_AUX_TEMP_LNI  ];
   const int    NRho       = AuxArray_Int[NUC_AUX_NRHO      ];
   const int    NTemp      = AuxArray_Int[NUC_AUX_NTORE     ];
   const int    NYe        = AuxArray_Int[NUC_AUX_NYE       ];
   const real  *logrho     = (real*)Table[NUC_TAB_RHO ];
   const real  *logtemp    = (real*)Table[NUC_TAB_TORE];
   const real  *yes        = (real*)Table[NUC_TAB_YE  ];

   const bool   NeedPres   = ( Need & HYB_NEED_ALL  );
   const bool   NeedCsqr   = ( Need & HYB_NEED_CSQR );
   const double lr         = log10( Dens_CGS );
   const double lt         = log10( Temp_Kelv*Kelvin2MeV );

   double Wgt[6];
   double Helm[HELM_DT_NOUT], Nuc[HYB_DT_NOUT];


// weight of the Helmholtz EoS and its derivatives
   Hybrid_eos_Weight( Wgt, Dens_CGS, Temp_Kelv, Dens_Stop, Temp_Stop, Dens_LnI, Temp_LnI );

// use the Helmholtz EoS alone below the nuclear EoS table
   if ( Wgt[0] < 1.0 )
   {
      if ( lr > (double)logrho[NRho-1]  ||  lt > (double)logtemp[NTemp-1]  ||
           Ye < (double)yes[0]  ||  Ye > (double)yes[NYe-1] )
         return 1;

      if ( lr < (double)logrho[0]  ||  lt < (double)logtemp[0] )
      {
         Wgt[0] = 1.0;
         for (int t=1; t<6; t++)    Wgt[t] = 0.0;
      }
   }

   const double W = Wgt[0];


// Helmholtz EoS with the energy and entropy offsets
   if ( W > 0.0 )
   {
      const real abar = (real)( 1.0/SumY );
      const real zbar = abar*(real)Ye;
      double Offset_Tmp[HYB_OFF_NVAR];
      const double *Off = Offset;

      if ( Off == NULL )
      {
         Hybrid_eos_Offset( Offset_Tmp, Ye, SumY, (double*)Table[NUC_TABLE_HYB_OFF],
                            AuxArray_Int[NUC_AUX_OFF_NYE], AuxArray_Int[NUC_AUX_OFF_NSUMY],
                            AuxArray_Flt[NUC_AUX_OFF_YE0], AuxArray_Flt[NUC_AUX_OFF_DYE],
                            AuxArray_Flt[NUC_AUX_OFF_SUMY0], AuxArray_Flt[NUC_AUX_OFF_DSUMY] );
         Off = Offset_Tmp;
      }

      Helm_eos_DensTemp( Helm, Dens_CGS, Temp_Kelv, Ye, abar, zbar,
                         AuxArray_Int[NUC_AUX_HELM_I], AuxArray_Int[NUC_AUX_HELM_J],
                         (double*)Table[NUC_TABLE_HELM], (double*)Table[NUC_TABLE_HELM_DD], (double*)Table[NUC_TABLE_HELM_DT],
                         (double*)Table[NUC_TABLE_HELM_DENS], (double*)Table[NUC_TABLE_HELM_TEMP] );

      Helm[HELM_DT_ENER] += Off[HYB_OFF_ENER];
      Helm[HELM_DT_ENTR] += Off[HYB_OFF_ENTR];
   }


// nuclear EoS
   if ( W < 1.0 )
      Hybrid_nuc_eos_DensTemp( Nuc, Dens_CGS, Temp_Kelv, lr, lt, Ye, Need, NRho, NTemp, NYe,
                               (real*)Table[NUC_TAB_ALL], logrho, logtemp, yes, AuxArray_Int[NUC_AUX_INT_MAIN] );


// blend
   if ( W == 1.0 )
   {
      Out[HYB_DT_PRES] = Helm[HELM_DT_PRES];
      Out[HYB_DT_ENER] = Helm[HELM_DT_ENER];
      Out[HYB_DT_ENTR] = Helm[HELM_DT_ENTR];
      Out[HYB_DT_DPDT] = Helm[HELM_DT_DPDT];
      Out[HYB_DT_DEDT] = Helm[HELM_DT_DEDT];
      Out[HYB_DT_DSDT] = Helm[HELM_DT_DSDT];
      Out[HYB_DT_DPDD] = Helm[HELM_DT_DPDD];
      Out[HYB_DT_CSQR] = SQR( Helm[HELM_DT_SOUND] );
   }

   else if ( W == 0.0 )
   {
      for (int v=0; v<HYB_DT_NOUT-1; v++)    Out[v] = Nuc[v];
   }

   else
   {
      const double Dens  = Dens_CGS;
      const double Temp  = Temp_Kelv;
      const double Dens2 = SQR( Dens );
      const double Wr    = Wgt[1];
      const double Wrr   = Wgt[2];
      const double WT    = Wgt[3];
      const double WTT   = Wgt[4];
      const double WrT   = Wgt[5];

      const double eH    = Helm[HELM_DT_ENER];
      const double sH    = Helm[HELM_DT_ENTR];
      const double eHT   = Helm[HELM_DT_DEDT];
      const double sHT   = Helm[HELM_DT_DSDT];

      const double eN    = Nuc [HYB_DT_ENER];
      const double sN    = Nuc [HYB_DT_ENTR];
      const double eNT   = Nuc [HYB_DT_DEDT];
      const double sNT   = Nuc [HYB_DT_DSDT];

      const double ds    = sH - sN;
      const double df    = ( eH - eN ) - Temp*ds;

      const double EnerT = W*eHT + (1.0-W)*eNT + 2.0*Temp*WT*ds - Temp*WTT*df;

      Out[HYB_DT_ENER] = W*eH  + (1.0-W)*eN  - Temp*WT*df;
      Out[HYB_DT_ENTR] = W*sH  + (1.0-W)*sN  - WT*df;
      Out[HYB_DT_DEDT] = EnerT;
      Out[HYB_DT_DSDT] = W*sHT + (1.0-W)*sNT + 2.0*WT*ds - WTT*df;

      if ( NeedPres )
      {
         const double PH    = Helm[HELM_DT_PRES];
         const double PHT   = Helm[HELM_DT_DPDT];
         const double PN    = Nuc [HYB_DT_PRES];
         const double PNT   = Nuc [HYB_DT_DPDT];
         const double dP    = PH - PN;
         const double PresT = W*PHT + (1.0-W)*PNT + WT*dP + Dens2*( WrT*df - Wr*ds );

         Out[HYB_DT_PRES] = W*PH + (1.0-W)*PN + Dens2*Wr*df;
         Out[HYB_DT_DPDT] = PresT;

         if ( NeedCsqr )
         {
            const double PHr   = Helm[HELM_DT_DPDD];
            const double PNr   = Nuc [HYB_DT_DPDD];
            const double PresR = W*PHr + (1.0-W)*PNr + 2.0*Wr*dP + ( 2.0*Dens*Wr + Dens2*Wrr )*df;

//          sound speed squared: c^2 = dP/drho|_T + T*(dP/dT|_rho)^2/(rho^2*c_v)
            const double Cs2_Mix = W*SQR( Helm[HELM_DT_SOUND] ) + (1.0-W)*Nuc[HYB_DT_CSQR];
            const double Cs2_Hyb = ( EnerT > 0.0 ) ? PresR + Temp*SQR(PresT)/( Dens2*EnerT ) : 0.0;
            const double Cs2_H   = ( eHT   > 0.0 ) ? PHr   + Temp*SQR(PHT  )/( Dens2*eHT   ) : 0.0;
            const double Cs2_N   = ( eNT   > 0.0 ) ? PNr   + Temp*SQR(PNT  )/( Dens2*eNT   ) : 0.0;
                  double Cs2     = Cs2_Mix + Cs2_Hyb - W*Cs2_H - (1.0-W)*Cs2_N;

            if (  !( Cs2 > 0.0 )  ||  EnerT <= 0.0  ||  eHT <= 0.0  ||  eNT <= 0.0  )   Cs2 = Cs2_Mix;

            Out[HYB_DT_DPDD] = PresR;
            Out[HYB_DT_CSQR] = Cs2;
         }

         else
         {
            Out[HYB_DT_DPDD] = NAN;
            Out[HYB_DT_CSQR] = NAN;
         }
      } // if ( NeedPres )

      else
      {
         Out[HYB_DT_PRES] = NAN;
         Out[HYB_DT_DPDT] = NAN;
         Out[HYB_DT_DPDD] = NAN;
         Out[HYB_DT_CSQR] = NAN;
      }
   } // if ( W == 1.0 ) ... else if ... else ...

   Out[HYB_DT_WEIGHT] = W;

   return 0;

} // FUNCTION : Hybrid_eos_DensTemp



//-----------------------------------------------------------------------------------------------
// Function    :  Hybrid_nuc_eos_DensTemp
// Description :  Thermodynamic variables of the nuclear EoS table and their derivatives at a given
//                density and temperature
//
// Note        :  1. Use the same interpolation as nuc_eos_C_linterp_some() and nuc_eos_C_cubinterp_some()
//                   --> Derivatives are those of the interpolation formula
//                   --> Interpolate in double precision so that the internal energy is smooth enough
//                       for the temperature iteration (log10(e) in single precision has a resolution of
//                       ~1e-6 relative, comparable to the tolerance)
//                2. Output in cgs and Kelvin with the layout of HYB_DT_* in NuclearEoS.h
//                   --> Internal energy includes the energy shift of the table
//                   --> Sound speed squared is taken from the table
//                3. Internal energy, entropy, and their temperature derivatives are always computed
//                   --> Pressure and its temperature derivative are computed only if (Need & HYB_NEED_PRES)
//                       Sound speed squared and d(pressure)/d(density) only if (Need & HYB_NEED_CSQR)
//                   --> The variables not computed are set to NAN
//
// Parameter   :  Out            : Output array with the size of HYB_DT_NOUT
//                Dens_CGS       : Mass density (g/cm^3)
//                Temp_Kelv      : Temperature (K)
//                lr             : log10(density in g/cm^3)
//                lt             : log10(temperature in MeV)
//                ye             : Electron fraction
//                Need           : Optional outputs (HYB_NEED_* in NuclearEoS.h)
//                nrho/ntemp/nye : Table dimensions
//                alltables      : Nuclear EoS table
//                logrho/...     : Table coordinates
//                IntScheme_Main : Interpolation scheme
//
// Return      :  Out[]
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
void Hybrid_nuc_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv,
                              const double lr, const double lt, const double ye, const int Need,
                              const int nrho, const int ntemp, const int nye, const real *alltables,
                              const real *logrho, const real *logtemp, const real *yes,
                              const int IntScheme_Main )
{

   const int  NVar         = 4;
   const int  VarIdx[NVar] = { NUC_VAR_IDX_PRES, NUC_VAR_IDX_EORT, NUC_VAR_IDX_ENTR, NUC_VAR_IDX_CSQR };
   const bool NeedPres     = ( Need & HYB_NEED_ALL  );
   const bool NeedCsqr     = ( Need & HYB_NEED_CSQR );
   const bool DoVar[NVar]  = { NeedPres, true, true, NeedCsqr };
   const long nxy          = (long)nrho*ntemp;
   const long nxyz         = nxy*nye;

// spacing of the equidistant (!!!) table
   const double dxi = (double)(nrho -1) / (double)( logrho [nrho -1] - logrho [0] );
   const double dyi = (double)(ntemp-1) / (double)( logtemp[ntemp-1] - logtemp[0] );
   const double dzi = (double)(nye  -1) / (double)( yes    [nye  -1] - yes    [0] );

   int    ix, iy, iz, np;
   double u[4], du[4], v[4], dv[4], w[4], dw[4];


// Catmull-Rom cubic interpolation away from the table boundaries (see nuc_eos_C_cubinterp_some())
   bool Cubic = ( IntScheme_Main == NUC_INT_CUBIC );

   if ( Cubic )
   {
      ix = (int)( ( lr - logrho [0] )*dxi );
      iy = (int)( ( lt - logtemp[0] )*dyi );
      iz = (int)( ( ye - yes    [0] )*dzi );

      if ( ix ==      0  ||  iy ==       0  ||  iz ==     0  ||
           ix >= nrho-2  ||  iy >= ntemp-2  ||  iz >= nye-2     )
         Cubic = false;
   }

   if ( Cubic )
   {
      np = 4;

      CatmullRom_Weight( ( lr - logrho [ix] )*dxi, u, du );
      CatmullRom_Weight( ( lt - logtemp[iy] )*dyi, v, dv );
      CatmullRom_Weight( ( ye - yes    [iz] )*dzi, w, dw );

      ix -= 1;
      iy -= 1;
      iz -= 1;
   }

// linear interpolation otherwise (see nuc_eos_C_linterp_some())
   else
   {
      np = 2;

      ix = 1 + (int)( ( lr - logrho [0] )*dxi );
      iy = 1 + (int)( ( lt - logtemp[0] )*dyi );
      iz = 1 + (int)( ( ye - yes    [0] )*dzi );

      ix = MAX(  1, MIN( ix, nrho -1 )  ) - 1;
      iy = MAX(  1, MIN( iy, ntemp-1 )  ) - 1;
      iz = MAX(  1, MIN( iz, nye  -1 )  ) - 1;

      const double delx = ( lr - logrho [ix] )*dxi;
      const double dely = ( lt - logtemp[iy] )*dyi;
      const double delz = ( ye - yes    [iz] )*dzi;

      u[0] = 1.0 - delx;   u[1] = delx;   du[0] = -1.0;   du[1] = 1.0;
      v[0] = 1.0 - dely;   v[1] = dely;   dv[0] = -1.0;   dv[1] = 1.0;
      w[0] = 1.0 - delz;   w[1] = delz;
   }


// interpolate the variables and their derivatives with respect to log10(rho) and log10(T)
// --> d/dlog10(rho) is only required for the pressure when computing the sound speed
   double Val[NVar], dVal_dlr[NVar], dVal_dlt[NVar];

   for (int n=0; n<NVar; n++)
   {
      if ( !DoVar[n] )  continue;

      const bool  DoDx = ( n == 0  &&  NeedCsqr );
      const real *pv   = alltables + nxyz*VarIdx[n] + ix + (long)iy*nrho + (long)iz*nxy;
      double f = 0.0, fx = 0.0, fy = 0.0;

      for (int k=0; k<np; k++)
      for (int j=0; j<np; j++)
      {
         const real *row = pv + (long)j*nrho + (long)k*nxy;
         double r = 0.0, rx = 0.0;

         for (int i=0; i<np; i++)
         {
            r += (double)row[i]*u[i];
            if ( DoDx )    rx += (double)row[i]*du[i];
         }

         f  += r *v [j]*w[k];
         fx += rx*v [j]*w[k];
         fy += r *dv[j]*w[k];
      }

      Val     [n] = f;
      dVal_dlr[n] = fx*dxi;
      dVal_dlt[n] = fy*dyi;
   } // for (int n=0; n<NVar; n++)


// convert to cgs
   const double ln10 = 2.302585092994046;
   const double Ener = pow( 10.0, Val[1] );

   Out[HYB_DT_ENER] = Ener;
   Out[HYB_DT_ENTR] = Val[2]*Const_kB_NA;
   Out[HYB_DT_DEDT] = Ener/Temp_Kelv*dVal_dlt[1];
   Out[HYB_DT_DSDT] = Const_kB_NA*dVal_dlt[2]/( Temp_Kelv*ln10 );

   if ( NeedPres )
   {
      const double Pres = pow( 10.0, Val[0] );

      Out[HYB_DT_PRES] = Pres;
      Out[HYB_DT_DPDT] = Pres/Temp_Kelv*dVal_dlt[0];
      Out[HYB_DT_DPDD] = ( NeedCsqr ) ? Pres/Dens_CGS*dVal_dlr[0] : NAN;
      Out[HYB_DT_CSQR] = ( NeedCsqr ) ? Val[3]                    : NAN;
   }

   else
   {
      Out[HYB_DT_PRES] = NAN;
      Out[HYB_DT_DPDT] = NAN;
      Out[HYB_DT_DPDD] = NAN;
      Out[HYB_DT_CSQR] = NAN;
   }

} // FUNCTION : Hybrid_nuc_eos_DensTemp



//-----------------------------------------------------------------------------------------------
// Function    :  Hybrid_eos_Weight
// Description :  Weight of the Helmholtz EoS in the free-energy blend and its derivatives
//
// Note        :  1. W = [1-S(x_rho)]*[1-S(x_T)], S(x) = 6x^5 - 15x^4 + 10x^3 (C2 smooth step)
//                2. x is linear in ln(rho) and ln(T) and clamped to [0,1]
//                3. Use 1-S(x) = (1-x)^3*(1+3x+6x^2) and clamp it to [0,1] so that W never leaves [0,1]
//                   by round-off (e.g., W = -1e-16 just below HELM_DENS_TRANS, where the callers would
//                   skip the Helmholtz EoS but still blend)
//
// Parameter   :  Wgt        : Output array: W, dW/drho, d2W/drho2, dW/dT, d2W/dT2, d2W/drho/dT
//                Dens_CGS   : Mass density (g/cm^3)
//                Temp_Kelv  : Temperature  (K)
//                Dens_Stop  : Lower end of the density     ramp (g/cm^3)
//                Temp_Stop  : Lower end of the temperature ramp (K)
//                Dens_LnI   : 1/ln(HELM_DENS_TRANS/HELM_DENS_STOP)
//                Temp_LnI   : 1/ln(HELM_TEMP_TRANS/HELM_TEMP_STOP)
//
// Return      :  Wgt[]
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
void Hybrid_eos_Weight( double *Wgt, const double Dens_CGS, const double Temp_Kelv,
                        const double Dens_Stop, const double Temp_Stop,
                        const double Dens_LnI, const double Temp_LnI )
{

   const double xr = log( Dens_CGS /Dens_Stop )*Dens_LnI;
   const double xt = log( Temp_Kelv/Temp_Stop )*Temp_LnI;

// A = 1-S(x_rho) and B = 1-S(x_T) with their derivatives with respect to ln(rho) and ln(T)
   double A = 1.0, Ax = 0.0, Axx = 0.0;
   double B = 1.0, Bx = 0.0, Bxx = 0.0;

   if      ( xr >= 1.0 )   A = 0.0;
   else if ( xr >  0.0 )
   {
      A   = CUBE(1.0-xr)*( 1.0 + 3.0*xr + 6.0*SQR(xr) );
      A   = fmin( fmax( A, 0.0 ), 1.0 );
      Ax  = -30.0*SQR(xr)*SQR(1.0-xr)*Dens_LnI;
      Axx = -60.0*xr*(1.0-xr)*(1.0-2.0*xr)*SQR(Dens_LnI);
   }

   if      ( xt >= 1.0 )   B = 0.0;
   else if ( xt >  0.0 )
   {
      B   = CUBE(1.0-xt)*( 1.0 + 3.0*xt + 6.0*SQR(xt) );
      B   = fmin( fmax( B, 0.0 ), 1.0 );
      Bx  = -30.0*SQR(xt)*SQR(1.0-xt)*Temp_LnI;
      Bxx = -60.0*xt*(1.0-xt)*(1.0-2.0*xt)*SQR(Temp_LnI);
   }

   Wgt[0] = A*B;
   Wgt[1] = Ax*B/Dens_CGS;
   Wgt[2] = ( Axx - Ax )*B/SQR(Dens_CGS);
   Wgt[3] = A*Bx/Temp_Kelv;
   Wgt[4] = A*( Bxx - Bx )/SQR(Temp_Kelv);
   Wgt[5] = Ax*Bx/( Dens_CGS*Temp_Kelv );

} // FUNCTION : Hybrid_eos_Weight



//-----------------------------------------------------------------------------------------------
// Function    :  Hybrid_eos_Offset
// Description :  Energy and entropy offsets of the Helmholtz EoS at a given composition
//
// Note        :  1. Bilinear interpolation in (Ye, SumY) of the table built by Hybrid_eos_Init()
//                2. Clamped to the table range
//                3. Table layout: Table[ iYe + NYe*( iSumY + NSumY*v ) ], v = HYB_OFF_ENER/HYB_OFF_ENTR
//
// Parameter   :  Offset      : Output array with the size of HYB_OFF_NVAR
//                Ye          : Electron fraction
//                SumY        : 1/Abar
//                Table       : Offset table
//                NYe/NSumY   : Table dimensions
//                Ye0/dYe     : First Ye   and spacing
//                SumY0/dSumY : First SumY and spacing
//
// Return      :  Offset[]
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
void Hybrid_eos_Offset( double *Offset, const double Ye, const double SumY, const double *Table,
                        const int NYe, const int NSumY, const double Ye0, const double dYe,
                        const double SumY0, const double dSumY )
{

   const double xy = fmin(  fmax( ( Ye   - Ye0   )/dYe,   0.0 ), (double)(NYe  -1)  );
   const double xs = fmin(  fmax( ( SumY - SumY0 )/dSumY, 0.0 ), (double)(NSumY-1)  );
   const int    iy = MIN( (int)xy, NYe  -2 );
   const int    is = MIN( (int)xs, NSumY-2 );
   const double ty = xy - iy;
   const double ts = xs - is;

   for (int v=0; v<HYB_OFF_NVAR; v++)
   {
      const double *t = Table + iy + NYe*( is + NSumY*v );

      Offset[v] = (1.0-ts)*( (1.0-ty)*t[0  ] + ty*t[1    ] )
                +      ts *( (1.0-ty)*t[NYe] + ty*t[NYe+1] );
   }

} // FUNCTION : Hybrid_eos_Offset



//-----------------------------------------------------------------------------------------------
// Function    :  CatmullRom_Weight
// Description :  Weights of the Catmull-Rom cubic interpolation and their derivatives
//
// Note        :  1. Same as nuc_eos_C_cubinterp_some()
//
// Parameter   :  t  : Normalized distance from the second stencil point (0 <= t < 1)
//                u  : Weights of the four stencil points
//                du : d(u)/dt
//
// Return      :  u[], du[]
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
void CatmullRom_Weight( const double t, double *u, double *du )
{

   const double t2 = SQR ( t );
   const double t3 = CUBE( t );

   u [0] = -0.5*t3 +     t2 - 0.5*t;
   u [1] =  1.5*t3 - 2.5*t2 + 1.0;
   u [2] = -1.5*t3 + 2.0*t2 + 0.5*t;
   u [3] =  0.5*t3 - 0.5*t2;

   du[0] = -1.5*t2 + 2.0*t - 0.5;
   du[1] =  4.5*t2 - 5.0*t;
   du[2] = -4.5*t2 + 4.0*t + 0.5;
   du[3] =  1.5*t2 -     t;

} // FUNCTION : CatmullRom_Weight



#endif // #ifdef HYBRID_EOS
#endif // #if ( MODEL == HYDRO  &&  EOS == EOS_NUCLEAR )
