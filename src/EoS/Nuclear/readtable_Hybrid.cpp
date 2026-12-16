#include "NuclearEoS.h"
#include "HelmholtzEoS.h"
#include "GAMER.h"

#if ( MODEL == HYDRO  &&  EOS == EOS_NUCLEAR )
#ifdef HYBRID_EOS



extern int     g_helm_imax;
extern int     g_helm_jmax;

extern double *g_helmholtz_table;
extern double *g_helmholtz_dd;
extern double *g_helmholtz_dt;
extern double *g_helm_dens;
extern double *g_helm_temp;

extern int     g_hyb_off_nye;
extern int     g_hyb_off_nsumy;
extern double  g_hyb_off_ye0;
extern double  g_hyb_off_dye;
extern double  g_hyb_off_sumy0;
extern double  g_hyb_off_dsumy;
extern double *g_hyb_off;
extern int     g_hyb_tab_nrho;
extern int     g_hyb_tab_ntemp;
extern real   *g_hyb_tab;

extern int     g_nrho;
extern int     g_ntemp;
extern int     g_nye;
extern double  g_energy_shift;

extern real   *g_alltables;
extern real   *g_logrho;
extern real   *g_logtemp;
extern real   *g_yes;



// prototypes
void Helm_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv, const double Ye,
                        const real abar, const real zbar, const int imax, const int jmax,
                        const double *helmholtz_table, const double *helmholtz_dd, const double *helmholtz_dt,
                        const double *helm_dens, const double *helm_temp );
void Hybrid_nuc_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv,
                              const double lr, const double lt, const double ye, const int Need,
                              const int nrho, const int ntemp, const int nye, const real *alltables,
                              const real *logrho, const real *logtemp, const real *yes,
                              const int IntScheme_Main );
void Hybrid_eos_Weight( double *Wgt, const double Dens_CGS, const double Temp_Kelv,
                        const double Dens_Stop, const double Temp_Stop,
                        const double Dens_LnI, const double Temp_LnI );
int  Hybrid_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv, const double Ye,
                          const double SumY, const int Need, const double *Offset,
                          const double AuxArray_Flt[], const int AuxArray_Int[],
                          const void *const Table[EOS_NTABLE_MAX] );
void EoS_SetAuxArray_Nuclear( double AuxArray_Flt[], int AuxArray_Int[] );
void Hybrid_eos( real *Out, const real *In, const int NTarget, const int *TargetIdx,
                 const real Temp_InitGuess, const double AuxArray_Flt[], const int AuxArray_Int[],
                 const void *const Table[EOS_NTABLE_MAX], const int keymode, int *keyerr, const real rfeps );


// offset table: Ye = [0.35, 0.60], SumY = [0.005, 0.300] (Abar = 3.3 - 200)
// --> the Ye range is restricted to that of the nuclear EoS table in Hybrid_eos_Init()
static const int    Off_NYe_Max = 26;
static const double Off_Ye_Min  = 0.35;
static const double Off_dYe     = 0.01;
static       int    Off_NYe;
static       double Off_Ye0;
static const int    Off_NSumY   = 60;
static const double Off_SumY0   = 0.005;
static const double Off_dSumY   = 0.005;

// sampling points of the blend zone used for fitting the offsets and checking the stability
// --> in log10(rho in g/cm^3) and log10(T in MeV)
static const double Sam_dlRho  = 0.05;
static const double Sam_dlTemp = 0.02;




//-------------------------------------------------------------------------------------
// Function    :  Hybrid_eos_Init
// Description :  Initialize the hybrid EoS (nuclear + Helmholtz)
//
// Note        :  1. Invoked by EoS_Init_Nuclear() after loading both the nuclear and Helmholtz EoS tables
//                2. Build the table of the energy and entropy offsets of the Helmholtz EoS on (Ye, SumY)
//                   --> For each composition, fit
//                          f_H + Offset_E - T*Offset_S = f_N
//                       in the least-squares sense over the blend zone (0 < W < 1), with the residual
//                       weighted by rho/P_N
//                   --> The extra pressure of the blend, rho^2*dW/drho*(f_H'-f_N), is then small
//                   --> The ranks share the work and combine the table by MPI_Allreduce()
//                3. Check the stability of the blend (c_v > 0 and c_s^2 > 0) over the same zone
//                4. Tabulate the blend for fast evaluation (see Hybrid_eos_Tab())
//                   --> Nodes in density and temperature: those of the nuclear EoS table refined by
//                       HYB_TAB_REFINE up to HELM_DENS_TRANS and HELM_TEMP_TRANS
//                       Nodes in Ye and SumY: those of the offset table
//                   --> Report the interpolation error against the direct evaluation
//                5. Record the offsets in the file "Record__HybridEoS"
//                6. See HybridEoS.cpp for the free-energy blend
//
// Parameter   :  None
//
// Return      :  EoS tables
//-------------------------------------------------------------------------------------
void Hybrid_eos_Init()
{

   if ( MPI_Rank == 0 )    Aux_Message( stdout, "%s ...\n", __FUNCTION__ );


// no blend table until it is built below
   g_hyb_tab_nrho   = 0;
   g_hyb_tab_ntemp  = 0;

   const double Dens_Stop  = EoS.Helm_Dens_Stop;
   const double Dens_Trans = EoS.Helm_Dens_Trans;
   const double Temp_Stop  = EoS.Helm_Temp_Stop;    // in MeV
   const double Temp_Trans = EoS.Helm_Temp_Trans;   // in MeV
   const double MeV2Kelvin = 1.0 / ( Const_kB_eV*1.0e-6 );


// check the runtime parameters
   if ( Dens_Stop >= Dens_Trans )
      Aux_Error( ERROR_INFO, "HELM_DENS_STOP (%14.7e) must be < HELM_DENS_TRANS (%14.7e) !!\n",
                 Dens_Stop, Dens_Trans );

   if ( Temp_Stop >= Temp_Trans )
      Aux_Error( ERROR_INFO, "HELM_TEMP_STOP (%14.7e) must be < HELM_TEMP_TRANS (%14.7e) !!\n",
                 Temp_Stop, Temp_Trans );

   if (  log10(Dens_Trans) >= g_logrho[g_nrho-1]  ||  log10(Temp_Trans) >= g_logtemp[g_ntemp-1]  )
      Aux_Error( ERROR_INFO, "HELM_DENS_TRANS (%14.7e) or HELM_TEMP_TRANS (%14.7e) lies above the nuclear EoS table !!\n",
                 Dens_Trans, Temp_Trans );

// restrict the Ye range of the offset table to that of the nuclear EoS table
// --> keep the nodes Off_Ye_Min + n*Off_dYe lying within the nuclear EoS table
   int iYe_Min = 0, iYe_Max = Off_NYe_Max - 1;

   while ( iYe_Min <= iYe_Max  &&  Off_Ye_Min + iYe_Min*Off_dYe < (double)g_yes[0]       )   iYe_Min ++;
   while ( iYe_Max >= iYe_Min  &&  Off_Ye_Min + iYe_Max*Off_dYe > (double)g_yes[g_nye-1] )   iYe_Max --;

   Off_Ye0 = Off_Ye_Min + iYe_Min*Off_dYe;
   Off_NYe = iYe_Max - iYe_Min + 1;

   while ( Off_NYe > 0  &&  Off_Ye0 + (Off_NYe-1)*Off_dYe > (double)g_yes[g_nye-1] )   Off_NYe --;

   if ( Off_NYe < 2 )
      Aux_Error( ERROR_INFO, "Ye range of the nuclear EoS table [%13.7e, %13.7e] does not cover two nodes of the offset table [%13.7e, %13.7e] !!\n",
                 g_yes[0], g_yes[g_nye-1], Off_Ye_Min, Off_Ye_Min + (Off_NYe_Max-1)*Off_dYe );

   if ( MPI_Rank == 0  &&  Off_NYe < Off_NYe_Max )
      Aux_Message( stdout, "   Ye range of the offset table restricted to [%6.3f, %6.3f] by the nuclear EoS table\n",
                   Off_Ye0, Off_Ye0 + (Off_NYe-1)*Off_dYe );


// 1. sampling points of the blend zone (0 < W < 1)
// --> the zone spans HELM_DENS_STOP < rho < HELM_DENS_TRANS at low temperature and
//     HELM_TEMP_STOP < T < HELM_TEMP_TRANS at all densities below HELM_DENS_TRANS
// --> sample down to 1e4 g/cm^3 (or 0.5 dex below HELM_DENS_STOP) and 0.6 dex below HELM_TEMP_STOP
   const double lRho_Min  = MAX(  MIN( 4.0, log10(Dens_Stop) - 0.5 ), (double)g_logrho [0] + 1.0e-6  );
   const double lTemp_Min = MAX(  log10(Temp_Stop) - 0.6,             (double)g_logtemp[0] + 1.0e-6  );
   const int    NRho_Sam  = (int)(  ( log10(Dens_Trans) - lRho_Min  )/Sam_dlRho  ) + 1;
   const int    NTemp_Sam = (int)(  ( log10(Temp_Trans) - lTemp_Min )/Sam_dlTemp ) + 1;

   double *Sam_Dens = new double [NRho_Sam*NTemp_Sam];
   double *Sam_Temp = new double [NRho_Sam*NTemp_Sam];
   int     NSam     = 0;

   for (int j=0; j<NTemp_Sam; j++)
   for (int i=0; i<NRho_Sam;  i++)
   {
      const double Dens = pow( 10.0, lRho_Min  + i*Sam_dlRho  );
      const double Temp = pow( 10.0, lTemp_Min + j*Sam_dlTemp )*MeV2Kelvin;
      double Wgt[6];

      Hybrid_eos_Weight( Wgt, Dens, Temp, Dens_Stop, Temp_Stop*MeV2Kelvin,
                         1.0/log(Dens_Trans/Dens_Stop), 1.0/log(Temp_Trans/Temp_Stop) );

      if ( Wgt[0] > 0.0  &&  Wgt[0] < 1.0 )
      {
         Sam_Dens[NSam] = Dens;
         Sam_Temp[NSam] = Temp;
         NSam ++;
      }
   }

   if ( NSam < 2 )   Aux_Error( ERROR_INFO, "too few sampling points (%d) in the blend zone !!\n", NSam );


// 2. fit the offsets
   g_hyb_off_nye   = Off_NYe;
   g_hyb_off_nsumy = Off_NSumY;
   g_hyb_off_ye0   = Off_Ye0;
   g_hyb_off_dye   = Off_dYe;
   g_hyb_off_sumy0 = Off_SumY0;
   g_hyb_off_dsumy = Off_dSumY;

   const long OffSize = (long)Off_NYe*Off_NSumY*HYB_OFF_NVAR;

   if (  ! ( g_hyb_off = (double*)malloc(OffSize*sizeof(double)) )  )
      Aux_Error( ERROR_INFO, "cannot allocate memory for EOS table !!\n" );

   double *Off_Local = new double [OffSize];
   double *fN_Sam    = new double [NSam];     // free energy of the nuclear EoS
   double *wN_Sam    = new double [NSam];     // weight rho/P_N

   for (long t=0; t<OffSize; t++)   Off_Local[t] = 0.0;

   for (int iy=MPI_Rank; iy<Off_NYe; iy+=MPI_NRank)
   {
      const double Ye = Off_Ye0 + iy*Off_dYe;

      for (int s=0; s<NSam; s++)
      {
         double Nuc[HYB_DT_NOUT];

         Hybrid_nuc_eos_DensTemp( Nuc, Sam_Dens[s], Sam_Temp[s], log10(Sam_Dens[s]), log10(Sam_Temp[s]/MeV2Kelvin),
                                  Ye, HYB_NEED_ALL, g_nrho, g_ntemp, g_nye, g_alltables, g_logrho, g_logtemp, g_yes, NUC_INT_SCHEME_MAIN );

         fN_Sam[s] = Nuc[HYB_DT_ENER] - Sam_Temp[s]*Nuc[HYB_DT_ENTR];
         wN_Sam[s] = SQR( Sam_Dens[s]/Nuc[HYB_DT_PRES] );
      }

      for (int is=0; is<Off_NSumY; is++)
      {
         const double SumY = Off_SumY0 + is*Off_dSumY;
         const real   Abar = (real)( 1.0/SumY );
         const real   Zbar = Abar*(real)Ye;

//       minimize sum_s w_s*( df0_s + Offset_E - tau_s*Offset_S' )^2 with tau = T/HELM_TEMP_TRANS
         double M00 = 0.0, M01 = 0.0, M11 = 0.0, R0 = 0.0, R1 = 0.0;

         for (int s=0; s<NSam; s++)
         {
            double Helm[HELM_DT_NOUT];

            Helm_eos_DensTemp( Helm, Sam_Dens[s], Sam_Temp[s], Ye, Abar, Zbar, g_helm_imax, g_helm_jmax,
                               g_helmholtz_table, g_helmholtz_dd, g_helmholtz_dt, g_helm_dens, g_helm_temp );

            const double df0 = ( Helm[HELM_DT_ENER] - Sam_Temp[s]*Helm[HELM_DT_ENTR] ) - fN_Sam[s];
            const double tau = Sam_Temp[s] / ( Temp_Trans*MeV2Kelvin );
            const double w   = wN_Sam[s];

            M00 += w;
            M01 -= w*tau;
            M11 += w*tau*tau;
            R0  -= w*df0;
            R1  += w*tau*df0;
         }

         const double Det = M00*M11 - M01*M01;

         if ( Det <= 0.0 )
            Aux_Error( ERROR_INFO, "singular least-squares fit of the offsets (Ye %13.7e, SumY %13.7e) !!\n", Ye, SumY );

         const long Idx = iy + (long)Off_NYe*is;

         Off_Local[ Idx + (long)Off_NYe*Off_NSumY*HYB_OFF_ENER ] = ( M11*R0 - M01*R1 )/Det;
         Off_Local[ Idx + (long)Off_NYe*Off_NSumY*HYB_OFF_ENTR ] = ( M00*R1 - M01*R0 )/Det / ( Temp_Trans*MeV2Kelvin );
      } // for (int is=0; is<Off_NSumY; is++)
   } // for (int iy=MPI_Rank; iy<Off_NYe; iy+=MPI_NRank)

   MPI_Allreduce( Off_Local, g_hyb_off, OffSize, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

   delete [] Off_Local;
   delete [] fN_Sam;
   delete [] wN_Sam;


// set the EoS table pointers
   h_EoS_Table[NUC_TABLE_HELM     ] = g_helmholtz_table;
   h_EoS_Table[NUC_TABLE_HELM_DD  ] = g_helmholtz_dd;
   h_EoS_Table[NUC_TABLE_HELM_DT  ] = g_helmholtz_dt;
   h_EoS_Table[NUC_TABLE_HELM_DENS] = g_helm_dens;
   h_EoS_Table[NUC_TABLE_HELM_TEMP] = g_helm_temp;
   h_EoS_Table[NUC_TABLE_HYB_OFF  ] = g_hyb_off;


// 3. check the stability of the blend: c_v > 0 and c_s^2 > 0
// --> report the number of sampling points with c_v <= 0, c_s^2 <= 0, and dP/drho|_T <= 0
//     (the last one is allowed as long as c_s^2 > 0)
   double AuxArray_Flt[EOS_NAUX_MAX];
   int    AuxArray_Int[EOS_NAUX_MAX];

   EoS_SetAuxArray_Nuclear( AuxArray_Flt, AuxArray_Int );

   long   NBad_Local[4] = { 0, 0, 0, 0 }, NBad[4];   // NBad[3]: dP/drho|_T <= 0 in the blend but > 0 in both EoSs
   long   NChk_Local    = 0,              NChk;
   double MinCv_Local[2] = { HUGE_NUMBER, HUGE_NUMBER };   // min c_v/c_v,mix and c_s^2/c_s,mix^2
   double MinLoc_Local[2][4];                              // (Dens, Temp in MeV, Ye, SumY) of the minima
   double BadRange_Local[8], BadRange[8];                  // -min and max of (Dens, Temp in MeV, Ye, SumY) with dP/drho|_T <= 0

   for (int t=0; t<8; t++)    BadRange_Local[t] = -HUGE_NUMBER;

   for (int iy=MPI_Rank; iy<Off_NYe; iy+=MPI_NRank)
   for (int is=0; is<Off_NSumY; is++)
   {
      const double Ye   = Off_Ye0   + iy*Off_dYe;
      const double SumY = Off_SumY0 + is*Off_dSumY;

      for (int s=0; s<NSam; s++)
      {
         double Hyb[HYB_DT_NOUT];

         if (  Hybrid_eos_DensTemp( Hyb, Sam_Dens[s], Sam_Temp[s], Ye, SumY, HYB_NEED_ALL, NULL,
                                    AuxArray_Flt, AuxArray_Int, h_EoS_Table )  )
            Aux_Error( ERROR_INFO, "hybrid EoS fails at (Dens %13.7e, Temp %13.7e K, Ye %13.7e, SumY %13.7e) !!\n",
                       Sam_Dens[s], Sam_Temp[s], Ye, SumY );

         const double W    = Hyb[HYB_DT_WEIGHT];
         const double Cv   = Hyb[HYB_DT_DEDT];
         const double Cs2  = Hyb[HYB_DT_DPDD] + Sam_Temp[s]*SQR( Hyb[HYB_DT_DPDT] )/( SQR(Sam_Dens[s])*Cv );

         if ( W <= 0.0  ||  W >= 1.0 )   continue;   // the Helmholtz EoS alone below the nuclear EoS table

//       heat capacities of the two EoSs for comparison
         double Helm[HELM_DT_NOUT], Nuc[HYB_DT_NOUT];
         const real Abar = (real)( 1.0/SumY );

         Helm_eos_DensTemp( Helm, Sam_Dens[s], Sam_Temp[s], Ye, Abar, Abar*(real)Ye, g_helm_imax, g_helm_jmax,
                            g_helmholtz_table, g_helmholtz_dd, g_helmholtz_dt, g_helm_dens, g_helm_temp );
         Hybrid_nuc_eos_DensTemp( Nuc, Sam_Dens[s], Sam_Temp[s], log10(Sam_Dens[s]), log10(Sam_Temp[s]/MeV2Kelvin),
                                  Ye, HYB_NEED_ALL, g_nrho, g_ntemp, g_nye, g_alltables, g_logrho, g_logtemp, g_yes, NUC_INT_SCHEME_MAIN );

         const double Cv_Mix  = W*Helm[HELM_DT_DEDT] + (1.0-W)*Nuc[HYB_DT_DEDT];
         const double Cs2_Mix = W*SQR( Helm[HELM_DT_SOUND] ) + (1.0-W)*Nuc[HYB_DT_CSQR];

         NChk_Local ++;
         if ( !( Cv                > 0.0 ) )  NBad_Local[0] ++;
         if ( !( Cs2               > 0.0 ) )  NBad_Local[1] ++;
         if ( !( Hyb[HYB_DT_DPDD] > 0.0 ) )  NBad_Local[2] ++;
         if ( !( Hyb[HYB_DT_DPDD] > 0.0 )  &&  Helm[HELM_DT_DPDD] > 0.0  &&  Nuc[HYB_DT_DPDD] > 0.0 )   NBad_Local[3] ++;

         if ( !( Hyb[HYB_DT_DPDD] > 0.0 ) )
         {
            const double Loc[4] = { Sam_Dens[s], Sam_Temp[s]/MeV2Kelvin, Ye, SumY };

            for (int t=0; t<4; t++)
            {
               BadRange_Local[t  ] = MAX( BadRange_Local[t  ], -Loc[t] );
               BadRange_Local[t+4] = MAX( BadRange_Local[t+4], +Loc[t] );
            }
         }

         const double Ratio[2] = { Cv/Cv_Mix, Cs2/Cs2_Mix };

         for (int t=0; t<2; t++)
         {
            if ( Ratio[t] < MinCv_Local[t] )
            {
               MinCv_Local [t]    = Ratio[t];
               MinLoc_Local[t][0] = Sam_Dens[s];
               MinLoc_Local[t][1] = Sam_Temp[s]/MeV2Kelvin;
               MinLoc_Local[t][2] = Ye;
               MinLoc_Local[t][3] = SumY;
            }
         }
      }
   } // iy, is

   struct { double Val; int Rank; } MinCv_In[2], MinCv[2];
   double MinLoc[2][4];

   for (int t=0; t<2; t++)
   {
      MinCv_In[t].Val  = MinCv_Local[t];
      MinCv_In[t].Rank = MPI_Rank;
   }

   MPI_Allreduce( NBad_Local,  NBad,   4, MPI_LONG,       MPI_SUM,    MPI_COMM_WORLD );
   MPI_Allreduce( &NChk_Local, &NChk,  1, MPI_LONG,       MPI_SUM,    MPI_COMM_WORLD );
   MPI_Allreduce( MinCv_In,    MinCv,  2, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD );
   MPI_Allreduce( BadRange_Local, BadRange, 8, MPI_DOUBLE, MPI_MAX,    MPI_COMM_WORLD );

   for (int t=0; t<2; t++)
   {
      if ( MPI_Rank == MinCv[t].Rank )    memcpy( MinLoc[t], MinLoc_Local[t], 4*sizeof(double) );
      MPI_Bcast( MinLoc[t], 4, MPI_DOUBLE, MinCv[t].Rank, MPI_COMM_WORLD );
   }

   delete [] Sam_Dens;
   delete [] Sam_Temp;

   if ( MPI_Rank == 0 )
   {
      Aux_Message( stdout, "   Blend zone check (%ld points; Ye = %4.2f-%4.2f, SumY = %5.3f-%5.3f):\n",
                   NChk, Off_Ye0, Off_Ye0+(Off_NYe-1)*Off_dYe, Off_SumY0, Off_SumY0+(Off_NSumY-1)*Off_dSumY );
      Aux_Message( stdout, "      c_v <= 0 : %ld,  c_s^2 <= 0 : %ld,  dP/drho|_T <= 0 : %ld (%ld with dP/drho|_T > 0 in both EoSs)\n",
                   NBad[0], NBad[1], NBad[2], NBad[3] );

      if ( NBad[2] > 0 )
      Aux_Message( stdout, "         --> within Dens %13.7e-%13.7e, Temp %13.7e-%13.7e MeV, Ye %5.3f-%5.3f, SumY %5.3f-%5.3f\n",
                   -BadRange[0], BadRange[4], -BadRange[1], BadRange[5], -BadRange[2], BadRange[6], -BadRange[3], BadRange[7] );

      const char *Label[2] = { "c_v/c_v,mix      ", "c_s^2/c_s,mix^2  " };

      for (int t=0; t<2; t++)
      Aux_Message( stdout, "      min %s = %13.7e at (Dens %13.7e, Temp %13.7e MeV, Ye %5.3f, SumY %5.3f)\n",
                   Label[t], MinCv[t].Val, MinLoc[t][0], MinLoc[t][1], MinLoc[t][2], MinLoc[t][3] );
   }

   if ( NBad[0] > 0  ||  NBad[1] > 0 )
      Aux_Error( ERROR_INFO, "unstable blend (c_v <= 0 or c_s^2 <= 0) --> check HELM_DENS_STOP/TRANS and HELM_TEMP_STOP/TRANS !!\n" );


// 4. tabulate the blend
// --> on the nodes of the nuclear EoS table in density and temperature refined by HYB_TAB_REFINE up to
//     the first nodes of the nuclear EoS table at or above HELM_DENS_TRANS and HELM_TEMP_TRANS
//     (the nuclear EoS alone is used beyond them)
// --> on the nodes of the offset table in Ye and SumY
// --> the ranks share the work and combine the table by MPI_Allreduce()
   const double Time_Tab = MPI_Wtime();

   int Tab_NRho = 0, Tab_NTemp = 0;

   while (  Tab_NRho  < g_nrho   &&  (double)g_logrho [Tab_NRho ] < log10(Dens_Trans)  )  Tab_NRho  ++;
   while (  Tab_NTemp < g_ntemp  &&  (double)g_logtemp[Tab_NTemp] < log10(Temp_Trans)  )  Tab_NTemp ++;

   Tab_NRho  = ( MIN( Tab_NRho +1, g_nrho  ) - 1 )*HYB_TAB_REFINE + 1;
   Tab_NTemp = ( MIN( Tab_NTemp+1, g_ntemp ) - 1 )*HYB_TAB_REFINE + 1;

// node spacing (must be consistent with Hybrid_eos_Tab())
   const double Tab_dlr = (double)( g_logrho [g_nrho -1] - g_logrho [0] ) / (double)( (g_nrho -1)*HYB_TAB_REFINE );
   const double Tab_dlt = (double)( g_logtemp[g_ntemp-1] - g_logtemp[0] ) / (double)( (g_ntemp-1)*HYB_TAB_REFINE );

   const long Tab_NNode = (long)Tab_NRho*Tab_NTemp*Off_NYe*Off_NSumY;
   const long Tab_Size  = Tab_NNode*HYB_TAB_NVAR;
   const long Tab_sT    = Tab_NRho;
   const long Tab_sY    = Tab_sT*Tab_NTemp;
   const long Tab_sS    = Tab_sY*Off_NYe;
   const long Tab_sV    = Tab_sS*Off_NSumY;

   if ( Tab_NRho < 2  ||  Tab_NTemp < 2 )
      Aux_Error( ERROR_INFO, "too few nodes in the blend table (NRho %d, NTemp %d) !!\n", Tab_NRho, Tab_NTemp );

   if ( Tab_Size > (long)__INT_MAX__ )
      Aux_Error( ERROR_INFO, "blend table is too large (%ld) !!\n", Tab_Size );

   if (  ! ( g_hyb_tab = (real*)malloc(Tab_Size*sizeof(real)) )  )
      Aux_Error( ERROR_INFO, "cannot allocate memory for EOS table !!\n" );

   real *Tab_Local   = new real [Tab_Size];
   int   NFail_Local = 0, NFail;

   for (long t=0; t<Tab_Size; t++)  Tab_Local[t] = (real)0.0;

   for (int iy=MPI_Rank; iy<Off_NYe; iy+=MPI_NRank)
   {
      const double Ye = Off_Ye0 + iy*Off_dYe;

#     pragma omp parallel for collapse( 3 ) schedule( static ) reduction( +:NFail_Local )
      for (int is=0; is<Off_NSumY; is++)
      for (int it=0; it<Tab_NTemp; it++)
      for (int ir=0; ir<Tab_NRho;  ir++)
      {
         const double SumY = Off_SumY0 + is*Off_dSumY;
         const double Dens = pow( 10.0, (double)g_logrho [0] + ir*Tab_dlr );
         const double Temp = pow( 10.0, (double)g_logtemp[0] + it*Tab_dlt )*MeV2Kelvin;
         const long   Idx  = ir + it*Tab_sT + iy*Tab_sY + is*Tab_sS;
         double Hyb[HYB_DT_NOUT];

         if (  Hybrid_eos_DensTemp( Hyb, Dens, Temp, Ye, SumY, HYB_NEED_ALL, NULL, AuxArray_Flt, AuxArray_Int,
                                    h_EoS_Table )  )
         {
            NFail_Local ++;
            continue;
         }

         Tab_Local[ Idx + HYB_TAB_PRES*Tab_sV ] = (real)log10( Hyb[HYB_DT_PRES] );
         Tab_Local[ Idx + HYB_TAB_ENER*Tab_sV ] = (real)Hyb[HYB_DT_ENER];
         Tab_Local[ Idx + HYB_TAB_ENTR*Tab_sV ] = (real)( Hyb[HYB_DT_ENTR]/Const_kB_NA );
         Tab_Local[ Idx + HYB_TAB_CSQR*Tab_sV ] = (real)Hyb[HYB_DT_CSQR];
      }
   } // for (int iy=MPI_Rank; iy<Off_NYe; iy+=MPI_NRank)

   MPI_Allreduce( &NFail_Local, &NFail, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );

   if ( NFail > 0 )
      Aux_Error( ERROR_INFO, "hybrid EoS fails at %d nodes of the blend table !!\n", NFail );

   MPI_Allreduce( Tab_Local, g_hyb_tab, (int)Tab_Size, MPI_GAMER_REAL, MPI_SUM, MPI_COMM_WORLD );

   delete [] Tab_Local;

   g_hyb_tab_nrho  = Tab_NRho;
   g_hyb_tab_ntemp = Tab_NTemp;

   h_EoS_Table[NUC_TABLE_HYB_TAB] = g_hyb_tab;

   EoS_SetAuxArray_Nuclear( AuxArray_Flt, AuxArray_Int );

   if ( MPI_Rank == 0 )
   {
      Aux_Message( stdout, "   Blend table: NRho %d (log10(rho) %.3f-%.3f), NTemp %d (log10(T/MeV) %.3f-%.3f), NYe %d, NSumY %d\n",
                   Tab_NRho, g_logrho[0], g_logrho[0]+(Tab_NRho-1)*Tab_dlr, Tab_NTemp, g_logtemp[0], g_logtemp[0]+(Tab_NTemp-1)*Tab_dlt,
                   Off_NYe, Off_NSumY );
      Aux_Message( stdout, "      %.1f MB, built in %.2f s\n", Tab_Size*sizeof(real)/1048576.0, MPI_Wtime()-Time_Tab );
   }


// 5. check the accuracy of the blend table against the direct evaluation
// --> at the centers of the table cells in density and temperature for a few compositions at and between
//     the nodes in Ye and SumY
// --> errors: |dP|/P, |de|/(P/rho), |ds|/s, |dc_s^2|/c_s^2, and |dP|/P of the energy inversion P(rho,e)
   if ( MPI_Rank == 0 )
   {
      const int    NChk_Ye           = 4;
      const int    NChk_SumY         = 6;
      const double iChk_Ye1          = (double)MIN( 10, Off_NYe-2 );   // nodes within the (restricted) offset table
      const double iChk_Ye2          = (double)MIN( 14, Off_NYe-2 );
      const double Chk_Ye[NChk_Ye]     = { Off_Ye0 + iChk_Ye1*Off_dYe, Off_Ye0 + (iChk_Ye1+0.5)*Off_dYe,
                                           Off_Ye0 + iChk_Ye2*Off_dYe, Off_Ye0 + (iChk_Ye2+0.5)*Off_dYe };
      const double Chk_SumY[NChk_SumY] = { Off_SumY0 +  2.0*Off_dSumY, Off_SumY0 +  2.5*Off_dSumY,
                                           Off_SumY0 +  8.0*Off_dSumY, Off_SumY0 +  8.5*Off_dSumY,
                                           Off_SumY0 + 11.0*Off_dSumY, Off_SumY0 + 11.5*Off_dSumY };
      const int    NTarget           = 4;
      const int    TargetIdx[NTarget] = { NUC_VAR_IDX_PRES, NUC_VAR_IDX_EORT, NUC_VAR_IDX_ENTR, NUC_VAR_IDX_CSQR };
      const int    TargetIdx_P[1]    = { NUC_VAR_IDX_PRES };
      const real   Tolerance         = (real)1.0e-6;

//    z = 0/1: Ye and SumY at the nodes with 0 < W < 1 / all W
//    z = 2/3: Ye and SumY between the nodes with 0 < W < 1 / all W
      double MaxErr[4][5], MaxLoc[4][5][5];   // MaxLoc: (Dens, Temp in MeV, Ye, SumY, W) of the maxima
      long   NChk_Tab[4] = { 0, 0, 0, 0 };

      for (int z=0; z<4; z++)
      for (int t=0; t<5; t++)    MaxErr[z][t] = 0.0;

      for (int jy=0; jy<NChk_Ye;   jy++)
      for (int js=0; js<NChk_SumY; js++)
      for (int it=0; it<Tab_NTemp-1; it++)
      for (int ir=0; ir<Tab_NRho-1;  ir++)
      {
         const double Ye      = Chk_Ye  [jy];
         const double SumY    = Chk_SumY[js];
         const double Dens    = pow( 10.0, (double)g_logrho [0] + ( ir + 0.5 )*Tab_dlr );
         const double Temp_MeV= pow( 10.0, (double)g_logtemp[0] + ( it + 0.5 )*Tab_dlt );
         double Hyb[HYB_DT_NOUT];

         if (  Hybrid_eos_DensTemp( Hyb, Dens, Temp_MeV*MeV2Kelvin, Ye, SumY, HYB_NEED_ALL, NULL,
                                    AuxArray_Flt, AuxArray_Int, h_EoS_Table )  )
            continue;

         real In[4] = { (real)Dens, (real)Temp_MeV, (real)Ye, (real)SumY };
         real Out[NTarget+1], Out_E[2];
         int  Err, Err_E;

         Hybrid_eos( Out, In, NTarget, TargetIdx, NULL_REAL, AuxArray_Flt, AuxArray_Int, h_EoS_Table,
                     NUC_MODE_TEMP, &Err, Tolerance );

         In[1] = (real)Hyb[HYB_DT_ENER];
         Hybrid_eos( Out_E, In, 1, TargetIdx_P, NULL_REAL, AuxArray_Flt, AuxArray_Int, h_EoS_Table,
                     NUC_MODE_ENGY, &Err_E, Tolerance );

         if ( Err  ||  Err_E )
            Aux_Error( ERROR_INFO, "hybrid EoS fails (Err %d, %d) at (Dens %13.7e, Temp %13.7e MeV, Ye %13.7e, SumY %13.7e) !!\n",
                       Err, Err_E, Dens, Temp_MeV, Ye, SumY );

         const double P_Rho  = Hyb[HYB_DT_PRES]/Dens;
         const double Err_V[5] = { fabs( Out[0]/Hyb[HYB_DT_PRES] - 1.0 ),
                                   fabs( Out[1] - Hyb[HYB_DT_ENER] )/P_Rho,
                                   fabs( Out[2]*Const_kB_NA/Hyb[HYB_DT_ENTR] - 1.0 ),
                                   fabs( Out[3]/Hyb[HYB_DT_CSQR] - 1.0 ),
                                   fabs( Out_E[0]/Hyb[HYB_DT_PRES] - 1.0 ) };
         const double W      = Hyb[HYB_DT_WEIGHT];
         const double Loc[5] = { Dens, Temp_MeV, Ye, SumY, W };

         const int z0 = ( jy%2 == 0  &&  js%2 == 0 ) ? 0 : 2;

         for (int z=z0; z<z0+2; z++)
         {
            if ( z == z0  &&  ( W <= 0.0  ||  W >= 1.0 ) )   continue;

            NChk_Tab[z] ++;
            for (int t=0; t<5; t++)
            {
               if ( Err_V[t] > MaxErr[z][t] )
               {
                  MaxErr[z][t] = Err_V[t];
                  for (int l=0; l<5; l++)    MaxLoc[z][t][l] = Loc[l];
               }
            }
         }
      } // jy, js, it, ir

      const char *Label[4] = { "nodes,   0 < W < 1", "nodes,   all W    ", "between, 0 < W < 1", "between, all W    " };

      Aux_Message( stdout, "      max error at the cell centers in density and temperature (Ye %.3f-%.3f, SumY %.4f-%.4f)\n",
                   Chk_Ye[0], Chk_Ye[NChk_Ye-1], Chk_SumY[0], Chk_SumY[NChk_SumY-1] );
      Aux_Message( stdout, "      --> Ye and SumY at the nodes (%ld/%ld points) and between the nodes (%ld/%ld points):\n",
                   NChk_Tab[0], NChk_Tab[1], NChk_Tab[2], NChk_Tab[3] );

      const char *Label_V[5] = { "dP/P      ", "de/(P/rho)", "ds/s      ", "dcs2/cs2  ", "dP/P(e)   " };

      for (int z=0; z<4; z++)
      for (int t=0; t<5; t++)
      Aux_Message( stdout, "         %s %s %9.3e at (Dens %9.3e, Temp %9.3e MeV, Ye %5.3f, SumY %6.4f, W %9.3e)\n",
                   Label[z], Label_V[t], MaxErr[z][t], MaxLoc[z][t][0], MaxLoc[z][t][1], MaxLoc[z][t][2],
                   MaxLoc[z][t][3], MaxLoc[z][t][4] );
   } // if ( MPI_Rank == 0 )


// 6. record the offsets
   if ( MPI_Rank == 0 )
   {
      const char FileName[] = "Record__HybridEoS";

      if ( Aux_CheckFileExist(FileName) )
         Aux_Message( stderr, "WARNING : file \"%s\" already exists and will be overwritten !!\n", FileName );

      FILE *File = fopen( FileName, "w" );

      fprintf( File, "# Energy and entropy offsets of the Helmholtz EoS in the hybrid EoS\n" );
      fprintf( File, "#    e_H' = e_H + Offset_E,  s_H' = s_H + Offset_S\n" );
      fprintf( File, "#    Offset_E includes the energy shift of the nuclear EoS table (%14.7e erg/g)\n", g_energy_shift );
      fprintf( File, "# HELM_DENS_STOP = %13.7e, HELM_DENS_TRANS = %13.7e g/cm^3\n", Dens_Stop, Dens_Trans );
      fprintf( File, "# HELM_TEMP_STOP = %13.7e, HELM_TEMP_TRANS = %13.7e MeV\n",    Temp_Stop, Temp_Trans );
      fprintf( File, "# number of sampling points in the blend zone = %d\n", NSam );
      fprintf( File, "#\n" );
      fprintf( File, "# %10s %12s %12s %22s %22s %22s\n",
               "Ye", "SumY", "Abar", "Offset_E [erg/g]", "Offset_E-Shift [erg/g]", "Offset_S [kB/baryon]" );

      for (int is=0; is<Off_NSumY; is++)
      for (int iy=0;  iy<Off_NYe;   iy++)
      {
         const long   Idx = iy + (long)Off_NYe*is;
         const double OE  = g_hyb_off[ Idx + (long)Off_NYe*Off_NSumY*HYB_OFF_ENER ];
         const double OS  = g_hyb_off[ Idx + (long)Off_NYe*Off_NSumY*HYB_OFF_ENTR ];

         fprintf( File, "  %10.4f %12.5e %12.5e %22.15e %22.15e %22.15e\n",
                  Off_Ye0+iy*Off_dYe, Off_SumY0+is*Off_dSumY, 1.0/(Off_SumY0+is*Off_dSumY),
                  OE, OE-g_energy_shift, OS/Const_kB_NA );
      }

      fclose( File );
   }


   if ( MPI_Rank == 0 )    Aux_Message( stdout, "%s ... done\n", __FUNCTION__ );

} // FUNCTION : Hybrid_eos_Init



#endif // #ifdef HYBRID_EOS
#endif // #if ( MODEL == HYDRO  &&  EOS == EOS_NUCLEAR )
