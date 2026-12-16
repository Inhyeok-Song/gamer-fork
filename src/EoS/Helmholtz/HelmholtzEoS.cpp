#include "HelmholtzEoS.h"

#if ( MODEL == HYDRO  &&  ( EOS == EOS_HELMHOLTZ  ||  defined HYBRID_EOS ) )



GPU_DEVICE static
double hermite_poly( const double z, const int TargetIdx );

GPU_DEVICE static
double biquintic_h5( const double *fi,  const double w0t,  const double w1t,
                     const double w2t,  const double w0mt, const double w1mt,
                     const double w2mt, const double w0d,  const double w1d,
                     const double w2d,  const double w0md, const double w1md,
                     const double w2md );

GPU_DEVICE static
double bicubic_h3( const double *fi,  const double w0t,  const double w1t,
                   const double w0mt, const double w1mt, const double w0d,
                   const double w1d,  const double w0md, const double w1md );

#ifdef __CUDACC__
GPU_DEVICE static
void Helm_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv, const double Ye,
                        const real abar, const real zbar, const int imax, const int jmax,
                        const double *helmholtz_table, const double *helmholtz_dd, const double *helmholtz_dt,
                        const double *helm_dens, const double *helm_temp );
#if ( EOS == EOS_HELMHOLTZ )
GPU_DEVICE static
int  Helm_eos_FindTemp( double *Out, double *Temp_Kelv, const double Dens_CGS, const double Var,
                        const double Ye, const real abar, const real zbar, const double Temp_IG_Kelv,
                        const int keymode, const double rfeps, const int imax, const int jmax,
                        const double *helmholtz_table, const double *helmholtz_dd, const double *helmholtz_dt,
                        const double *helm_dens, const double *helm_temp );
#endif
#endif




//-----------------------------------------------------------------------------------------------
// Function    :  Helm_eos_DensTemp
// Description :  Compute the thermodynamic variables of the Helmholtz EoS at a given density and
//                temperature by searching a pre-calculated Helmholtz free energy table
//
// Note        :  1. Ions (ideal gas characterized by abar), electrons and positrons (table),
//                   radiation, and Coulomb corrections (Timmes & Swesty 2000)
//                2. Input and output are in cgs and Kelvin
//                3. Shared by the standalone Helmholtz EoS (EOS_HELMHOLTZ) and the hybrid EoS (HYBRID_EOS)
//                   --> The callers find the temperature for a given energy/pressure/entropy
//
// Parameter   :  Out             : Output array with the size of HELM_DT_NOUT (see HELM_DT_* in HelmholtzEoS.h)
//                Dens_CGS        : Mass density                (g/cm^3)
//                Temp_Kelv       : Temperature                 (K)
//                Ye              : Electron fraction
//                abar            : Average mass number
//                zbar            : Average atomic number
//                imax            : Number of density     points in the Helmholtz EoS table
//                jmax            : Number of temperature points in the Helmholtz EoS table
//                helmholtz_table : Helmholtz free energy and its derivatives
//                helmholtz_dd    : Density     spacings of the table
//                helmholtz_dt    : Temperature spacings of the table
//                helm_dens       : Density     grid of the table
//                helm_temp       : Temperature grid of the table
//
// Return      :  Out[]
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
void Helm_eos_DensTemp( double *Out, const double Dens_CGS, const double Temp_Kelv, const double Ye,
                        const real abar, const real zbar, const int imax, const int jmax,
                        const double *helmholtz_table, const double *helmholtz_dd, const double *helmholtz_dt,
                        const double *helm_dens, const double *helm_temp )
{

   const double tstp  = ( Const_thi - Const_tlo ) / ( jmax - 1 );
   const double tstpi = 1.0 / tstp;
   const double dstp  = ( Const_dhi - Const_dlo ) / ( imax - 1 );
   const double dstpi = 1.0 / dstp;


// enter the table with Ye*Dens_CGS
   const double YeDens    = Ye*Dens_CGS;
   const double _Dens_CGS = 1.0/Dens_CGS;

// density difference
   int    iat = int(  ( LOG10(YeDens) - Const_dlo ) * dstpi  );
          iat = MAX( 0, MIN(iat, imax-2) );

   double xd  = MAX(  ( YeDens - helm_dens[iat] ) * helmholtz_dd[iat*5 + 2], 0.0  );
   double mxd = 1.0 - xd;

// the six density basis functions
   double si0d    =  hermite_poly( xd,  PSI0   );
   double si1d    =  hermite_poly( xd,  PSI1   ) * helmholtz_dd[iat*5 + 0];
   double si2d    =  hermite_poly( xd,  PSI2   ) * helmholtz_dd[iat*5 + 1];

   double si0md   =  hermite_poly( mxd, PSI0   );
   double si1md   = -hermite_poly( mxd, PSI1   ) * helmholtz_dd[iat*5 + 0];
   double si2md   =  hermite_poly( mxd, PSI2   ) * helmholtz_dd[iat*5 + 1];

// derivatives of the weight functions
   double dsi0d   =  hermite_poly( xd,  DPSI0  ) * helmholtz_dd[iat*5 + 2];
   double dsi1d   =  hermite_poly( xd,  DPSI1  );
   double dsi2d   =  hermite_poly( xd,  DPSI2  ) * helmholtz_dd[iat*5 + 0];

   double dsi0md  = -hermite_poly( mxd, DPSI0  ) * helmholtz_dd[iat*5 + 2];
   double dsi1md  =  hermite_poly( mxd, DPSI1  );
   double dsi2md  = -hermite_poly( mxd, DPSI2  ) * helmholtz_dd[iat*5 + 0];

// now get the pressure derivative with density, chemical potential, and
// electron positron number densities
// get the interpolation weight functions
   double xsi0d   =  hermite_poly( xd,  XPSI0  );
   double xsi1d   =  hermite_poly( xd,  XPSI1  ) * helmholtz_dd[iat*5 + 0];

   double xsi0md  =  hermite_poly( mxd, XPSI0  );
   double xsi1md  = -hermite_poly( mxd, XPSI1  ) * helmholtz_dd[iat*5 + 0];

// derivatives of weight functions
   double xdsi0d  =  hermite_poly( xd,  XDPSI0 ) * helmholtz_dd[iat*5 + 2];
   double xdsi1d  =  hermite_poly( xd,  XDPSI1 );

   double xdsi0md = -hermite_poly( mxd, XDPSI0 ) * helmholtz_dd[iat*5 + 2];
   double xdsi1md =  hermite_poly( mxd, XDPSI1 );


   const int jmax_HELM = jmax*HELM_TABLE_NVAR;


// radiation section
   const double ytot1      = 1.0 / abar;
   const double _Temp_Kelv = 1.0 / Temp_Kelv;

   const double kt        = Temp_Kelv * Const_kB;
   const double kt_inv    = 1.0 / kt;

   const double prad    = Const_rad_ai3 * SQR(  SQR ( Temp_Kelv )  );
   const double dpraddd = 0.0;
   const double dpraddt = 4.0 * prad * _Temp_Kelv;

   const double erad    = 3.0 * prad * _Dens_CGS;
   const double deraddt = 3.0 * dpraddt * _Dens_CGS;

   const double srad    = ( prad*_Dens_CGS + erad ) * _Temp_Kelv;
   const double dsraddt = ( dpraddt*_Dens_CGS + deraddt - srad ) * _Temp_Kelv;


// ion section
   const double xni     = Const_NA * ytot1 * Dens_CGS;
   const double dxnidd  = Const_NA * ytot1;

   const double pion    = xni * kt;
   const double dpiondd = dxnidd * kt;
   const double dpiondt = xni * Const_kB;

   const double eion    = 1.5 * pion * _Dens_CGS;
   const double deiondt = 1.5 * dpiondt * _Dens_CGS;


// sackur-tetrode equation for the ion entropy of
// a single ideal gas characterized by abar
   double x = SQR( abar ) * sqrt( abar ) * _Dens_CGS / Const_NA;
   double s = Const_sioncon * Temp_Kelv;
   double z = x * s * sqrt( s );
   double y = log( z );

   const double sion    = ( pion*_Dens_CGS + eion ) * _Temp_Kelv + Const_kB_NA * ytot1 * y;
   const double dsiondt = ( dpiondt*_Dens_CGS + deiondt ) * _Temp_Kelv - ( pion*_Dens_CGS + eion ) * SQR( _Temp_Kelv )
                        + 1.5 * Const_kB_NA * _Temp_Kelv * ytot1;

// temperature difference
   int jat = int(  ( LOG10(Temp_Kelv) - Const_tlo ) * tstpi  );
       jat = MAX( 0, MIN(jat, jmax-2) );

   double fi[36];
   int arr_idx_9[9] = { 0, 2, 4, 1, 3, 5, 6, 7, 8 };

   for (int k=0; k<9; k++) {  const int kidx = arr_idx_9[k];
   for (int j=0; j<2; j++) {  const int jidx = ((jat+j)*HELM_TABLE_NVAR);
   for (int i=0; i<2; i++) {
      fi[4*k + 2*j + i] = helmholtz_table[ ((iat+i)*jmax_HELM) + jidx + kidx ];
   }}}

// various differences
   double xt  = MAX(  ( Temp_Kelv - helm_temp[jat] ) * helmholtz_dt[jat*5 + 2], 0.0  );
   double mxt = 1.0 - xt;

// the six temperature basis functions
   double si0t    =  hermite_poly( xt,  PSI0   );
   double si1t    =  hermite_poly( xt,  PSI1   ) * helmholtz_dt[jat*5 + 0];
   double si2t    =  hermite_poly( xt,  PSI2   ) * helmholtz_dt[jat*5 + 1];

   double si0mt   =  hermite_poly( mxt, PSI0   );
   double si1mt   = -hermite_poly( mxt, PSI1   ) * helmholtz_dt[jat*5 + 0];
   double si2mt   =  hermite_poly( mxt, PSI2   ) * helmholtz_dt[jat*5 + 1];

// derivatives of the weight functions
   double dsi0t   =  hermite_poly( xt,  DPSI0  ) * helmholtz_dt[jat*5 + 2];
   double dsi1t   =  hermite_poly( xt,  DPSI1  );
   double dsi2t   =  hermite_poly( xt,  DPSI2  ) * helmholtz_dt[jat*5 + 0];

   double dsi0mt  = -hermite_poly( mxt, DPSI0  ) * helmholtz_dt[jat*5 + 2];
   double dsi1mt  =  hermite_poly( mxt, DPSI1  );
   double dsi2mt  = -hermite_poly( mxt, DPSI2  ) * helmholtz_dt[jat*5 + 0];

// second derivatives of the weight functions
   double ddsi0t  =  hermite_poly( xt,  DDPSI0 ) * helmholtz_dt[jat*5 + 3];
   double ddsi1t  =  hermite_poly( xt,  DDPSI1 ) * helmholtz_dt[jat*5 + 2];
   double ddsi2t  =  hermite_poly( xt,  DDPSI2 );

   double ddsi0mt =  hermite_poly( mxt, DDPSI0 ) * helmholtz_dt[jat*5 + 3];
   double ddsi1mt = -hermite_poly( mxt, DDPSI1 ) * helmholtz_dt[jat*5 + 2];
   double ddsi2mt =  hermite_poly( mxt, DDPSI2 );

// the free energy
   double free  = biquintic_h5( fi, si0t, si1t, si2t, si0mt, si1mt, si2mt,
                                si0d, si1d, si2d, si0md, si1md, si2md );

// derivative with respect to density
   double df_d  = biquintic_h5( fi, si0t, si1t,  si2t, si0mt, si1mt, si2mt,
                                dsi0d, dsi1d, dsi2d, dsi0md, dsi1md, dsi2md );

// derivative with respect to temperature
   double df_t  = biquintic_h5( fi, dsi0t, dsi1t, dsi2t, dsi0mt, dsi1mt, dsi2mt,
                                si0d, si1d, si2d, si0md, si1md, si2md );


// derivative with respect to temperature**2
   double df_tt = biquintic_h5( fi, ddsi0t, ddsi1t, ddsi2t, ddsi0mt, ddsi1mt, ddsi2mt,
                                si0d, si1d, si2d, si0md, si1md, si2md );

// derivative with respect to temperature and density
   double df_dt = biquintic_h5( fi, dsi0t, dsi1t, dsi2t, dsi0mt, dsi1mt, dsi2mt,
                                dsi0d, dsi1d, dsi2d, dsi0md, dsi1md, dsi2md );

// now get the pressure derivative with density, chemical potential, and
// electron positron number densities
// get the interpolation weight functions
   double xsi0t   =  hermite_poly( xt,  XPSI0  );
   double xsi1t   =  hermite_poly( xt,  XPSI1  ) * helmholtz_dt[jat*5 + 0];

   double xsi0mt  =  hermite_poly( mxt, XPSI0  );
   double xsi1mt  = -hermite_poly( mxt, XPSI1  ) * helmholtz_dt[jat*5 + 0];

// look in the pressure derivative only once
   int arr_idx_4[4] = { 9, 11, 10, 12 };

   for (int k=0; k<4; k++) {  const int kidx = arr_idx_4[k];
   for (int j=0; j<2; j++) {  const int jidx = ((jat+j)*HELM_TABLE_NVAR);
   for (int i=0; i<2; i++) {
      fi[4*k + 2*j + i] = helmholtz_table[ ((iat+i)*jmax_HELM) + jidx + kidx ];
   }}}

// pressure derivative with density
   double dpepdd = bicubic_h3( fi, xsi0t, xsi1t, xsi0mt, xsi1mt,
                               xsi0d, xsi1d, xsi0md, xsi1md );
          dpepdd = MAX( Ye * dpepdd, Helm_Tolerance );


// look in the electron chemical potential table only once
   arr_idx_4[0] = 13;  arr_idx_4[1] = 15;  arr_idx_4[2] = 14;  arr_idx_4[3] = 16;

   for (int k=0; k<4; k++) {  const int kidx = arr_idx_4[k];
   for (int j=0; j<2; j++) {  const int jidx = ((jat+j)*HELM_TABLE_NVAR);
   for (int i=0; i<2; i++) {
      fi[4*k + 2*j + i] = helmholtz_table[ ((iat+i)*jmax_HELM) + jidx + kidx ];
   }}}

// electron chemical potnetial
   const double etaele = bicubic_h3( fi, si0t, si1t, si0mt, si1mt,
                                     si0d, si1d, si0md, si1md );

// derivative with respect to density
   x = bicubic_h3( fi, xsi0t, xsi1t, xsi0mt, xsi1mt,
                   xdsi0d, xdsi1d, xdsi0md, xdsi1md );


// look in the number density table only once
   arr_idx_4[0] = 17;  arr_idx_4[1] = 19;  arr_idx_4[2] = 18;  arr_idx_4[3] = 20;

   for (int k=0; k<4; k++) {  const int kidx = arr_idx_4[k];
   for (int j=0; j<2; j++) {  const int jidx = ((jat+j)*HELM_TABLE_NVAR);
   for (int i=0; i<2; i++) {
      fi[4*k + 2*j + i] = helmholtz_table[ ((iat+i)*jmax_HELM) + jidx + kidx ];
   }}}

// the desired electron-positron thermodynamic quantities

// dpepdd at high temperatures and low density is below the
// floating point limit of the subtraction of two large terms.
// since dpresdd doesn't enter the maxwell relations at all, use the
// bicubic interpolation done above instead of the formally correct expression
          x      = SQR( YeDens );
   double pele   = x * df_d;
   double dpepdt = x * df_dt;
          s      = dpepdd/Ye - 2.0 * YeDens * df_d;

          x      = SQR( Ye );
   double sele   = -df_t * Ye;
   double dsepdt = -df_tt * Ye;

   double eele   = Ye*free + Temp_Kelv * sele;
   double deepdt = Temp_Kelv * dsepdt;


// coulomb section:
//
// uniform background corrections only
// from yakovlev & shalybkov 1989
// lami is the average ion seperation
// plasg is the plasma coupling parameter
   const double third = 1.0/3.0;

                z     = 4.0/3.0 * M_PI;
                s     = z * xni;
   const double dsdd  = z * dxnidd;

   const double lami     = 1.0 / pow( s, third );
   const double inv_lami = 1.0 / lami;
                z        = -third * lami;
   const double lamidd   = z * dsdd/s;

   const double plasg   = SQR( zbar )*Const_esqu*kt_inv*inv_lami;
                z       = -plasg * inv_lami;
   const double plasgdd = z * lamidd;
   const double plasgdt = -plasg*kt_inv * Const_kB;

   double pcoul    = 0.0;  double dpcouldd = 0.0;  double dpcouldt = 0.0;  double ecoul    = 0.0;
   double decouldd = 0.0;  double decouldt = 0.0;  double scoul    = 0.0;  double dscouldt = 0.0;

   if ( plasg >= 1.0 ) {
      x        = pow( plasg, 0.25 );
      y        = Const_kB_NA * ytot1;
      ecoul    = y * Temp_Kelv * ( Const_a1 * plasg + Const_b1 * x + Const_c1 / x + Const_d1 );
      pcoul    = third * Dens_CGS * ecoul;
      scoul    = -y * (  3.0 * Const_b1 * x - 5.0 * Const_c1 / x + Const_d1 * ( log(plasg) - 1.0 ) - Const_e1  );

      y        = Const_NA * ytot1 * kt * (  Const_a1 + 0.25 / plasg * ( Const_b1 * x - Const_c1 / x )  );
      decouldd = y * plasgdd;
      decouldt = y * plasgdt + ecoul * _Temp_Kelv;

      y        = third * Dens_CGS;
      dpcouldd = third * ecoul + y * decouldd;
      dpcouldt = y * decouldt;

      y        = - Const_kB_NA * ytot1 / plasg * ( 0.75 * Const_b1 * x + 1.25 * Const_c1 / x + Const_d1 );
      dscouldt = y * plasgdt;
   }

   else if ( plasg < 1.0 ) {
      x        = plasg*sqrt( plasg );
      y        = pow( plasg, Const_b2 );
      z        = Const_c2 * x - third * Const_a2 * y;
      pcoul    = -pion * z;
      ecoul    = 3.0 * pcoul * _Dens_CGS;
      scoul    = -Const_kB_NA * ytot1 *(  Const_c2 * x - Const_a2 * ( Const_b2 - 1.0 ) / Const_b2 * y  );

      s        = 1.5 * Const_c2 * x / plasg - third * Const_a2 * Const_b2 * y / plasg;
      dpcouldd = -dpiondd * z - pion * s * plasgdd;
      dpcouldt = -dpiondt * z - pion * s * plasgdt;

      s        = 3.0 * _Dens_CGS;
      decouldd = s * dpcouldd - ecoul * _Dens_CGS;
      decouldt = s * dpcouldt;

      s        = - Const_kB_NA * ytot1 / plasg  * ( 1.5 * Const_c2 * x - Const_a2 * ( Const_b2 - 1.0 ) * y );
      dscouldt = s * plasgdt;
   }

// bomb proof
   x = prad + pion + pele + pcoul;
   y = erad + eion + eele + ecoul;
   z = srad + sion + sele + scoul;

   if ( x <= 0.0  ||  y <= 0.0 ) {
      pcoul    = 0.0;  dpcouldd = 0.0;  dpcouldt = 0.0;  ecoul    = 0.0;
      decouldd = 0.0;  decouldt = 0.0;  scoul    = 0.0;  dscouldt = 0.0;
   }


// sum all the gas components
   const double pgas = pion + pele + pcoul;
   const double egas = eion + eele + ecoul;
   const double sgas = sion + sele + scoul;

   const double dpgasdd = dpiondd + dpepdd + dpcouldd;
   const double dpgasdt = dpiondt + dpepdt + dpcouldt;
   const double degasdt = deiondt + deepdt + decouldt;
   const double dsgasdt = dsiondt + dsepdt + dscouldt;

// add in radiation to get the total
   const double pres    = prad + pgas;
   const double ener    = erad + egas;
   const double entr    = srad + sgas;

   const double dpresdd = dpraddd + dpgasdd;
   const double dpresdt = dpraddt + dpgasdt;
   const double denerdt = deraddt + degasdt;
   const double dentrdt = dsraddt + dsgasdt;


// for the totals
// the temperature and density exponents (c&g 9.81 9.82)
// the specific heat at constant volume (c&g 9.92)
// the third adiabatic exponent (c&g 9.93)
// the first adiabatic exponent (c&g 9.97)
// the second adiabatic exponent (c&g 9.105)
// the specific heat at constant pressure (c&g 9.98)
// and relativistic formula for the sound speed (c&g 14.29)
   const double zz    = pres * _Dens_CGS;
   const double zzi   = Dens_CGS / pres;
   const double chit  = Temp_Kelv / pres * dpresdt;
   const double chid  = dpresdd * zzi;
         double cv    = denerdt;
                x     = zz * chit / ( Temp_Kelv * cv );
   const double gam1  = chit * x + chid;
                z     = 1.0 + ( ener + SQR(Const_c) ) * zzi;
   const double sound = Const_c * SQRT( gam1 / z );


// output variables
   Out[HELM_DT_PRES ] = pres;
   Out[HELM_DT_ENER ] = ener;
   Out[HELM_DT_ENTR ] = entr;
   Out[HELM_DT_DPDT ] = dpresdt;
   Out[HELM_DT_DEDT ] = denerdt;
   Out[HELM_DT_DSDT ] = dentrdt;
   Out[HELM_DT_DPDD ] = dpresdd;
   Out[HELM_DT_SOUND] = sound;

} // FUNCTION : Helm_eos_DensTemp



#if ( EOS == EOS_HELMHOLTZ )
//-----------------------------------------------------------------------------------------------
// Function    :  Helm_eos_FindTemp
// Description :  Find the temperature for a given density and specific internal energy, entropy,
//                or pressure, and return the thermodynamic variables of the Helmholtz EoS there
//
// Note        :  1. Invoked by the standalone Helmholtz EoS (EOS_HELMHOLTZ)
//                   --> The hybrid EoS finds the temperature of the blended free energy in Hybrid_eos()
//                2. Safeguarded Newton-Raphson iteration in log10(T)
//                   --> Energy, entropy, and pressure increase monotonically with temperature, so a bracket
//                       [lo, hi] is updated from the sign of the residual, and a bisection step is taken
//                       whenever a Newton step leaves the bracket
//                3. Temperature is restricted to the table range 10^Const_tlo <= T <= 10^Const_thi
//                4. Use the input temperature directly in the temperature mode
//
// Parameter   :  Out             : Output array with the size of HELM_DT_NOUT (see HELM_DT_* in HelmholtzEoS.h)
//                Temp_Kelv       : Temperature found (K)
//                Dens_CGS        : Mass density (g/cm^3)
//                Var             : Specific internal energy (erg/g)      (keymode = HELM_MODE_ENGY)
//                                  Temperature              (K)          (keymode = HELM_MODE_TEMP)
//                                  Specific entropy         (erg/g/K)    (keymode = HELM_MODE_ENTR)
//                                  Pressure                 (dyne/cm^2)  (keymode = HELM_MODE_PRES)
//                Ye              : Electron fraction
//                abar            : Average mass number
//                zbar            : Average atomic number
//                Temp_IG_Kelv    : Initial guess of temperature (K)
//                                  --> Estimated from an ideal gas and radiation if <= 0.0
//                keymode         : HELM_MODE_ENGY/TEMP/ENTR/PRES
//                rfeps           : Relative tolerance
//                imax ...        : See Helm_eos_DensTemp()
//
// Return      :  Error code (HELM_ERR_* in HelmholtzEoS.h), Out[], Temp_Kelv
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
int Helm_eos_FindTemp( double *Out, double *Temp_Kelv, const double Dens_CGS, const double Var,
                       const double Ye, const real abar, const real zbar, const double Temp_IG_Kelv,
                       const int keymode, const double rfeps, const int imax, const int jmax,
                       const double *helmholtz_table, const double *helmholtz_dd, const double *helmholtz_dt,
                       const double *helm_dens, const double *helm_temp )
{

   const int    MaxIter  = 100;
   const double lTemp_Lo = Const_tlo;            // table range in log10(T)
   const double lTemp_Hi = Const_thi;
   const double ln10     = 2.302585092994046;
   const double dlT_Min  = 1.0e-14;              // minimum bracket width in log10(T)


// check the input (also catch NaN)
   *Temp_Kelv = NULL_REAL;

   if (  !( Dens_CGS > 0.0 )  ||  !( Ye > 0.0 )  ||  !( abar > (real)0.0 )  ||  Var != Var  )
      return HELM_ERR_INPUT;

   if (  keymode != HELM_MODE_ENTR  &&  !( Var > 0.0 )  )
      return HELM_ERR_INPUT;


// 1. temperature mode
   if ( keymode == HELM_MODE_TEMP )
   {
      const double lTemp = log10( Var );

      if ( lTemp < lTemp_Lo )    return HELM_ERR_BELOW;
      if ( lTemp > lTemp_Hi )    return HELM_ERR_ABOVE;

      Helm_eos_DensTemp( Out, Dens_CGS, Var, Ye, abar, zbar, imax, jmax,
                         helmholtz_table, helmholtz_dd, helmholtz_dt, helm_dens, helm_temp );
      *Temp_Kelv = Var;

      return HELM_ERR_NONE;
   }


// 2. energy, entropy, and pressure modes
// 2-1. initial guess
   double Temp_IG = Temp_IG_Kelv;

   if ( !( Temp_IG > 0.0 ) )
   {
//    ideal gas of ions and non-degenerate electrons and radiation
//    --> both overestimate the temperature, so take the smaller one
      const double NkB = Const_kB*Const_NA*( 1.0/(double)abar + Ye );

      switch ( keymode )
      {
         case HELM_MODE_ENGY : Temp_IG = fmin( Var/(1.5*NkB),      pow( Dens_CGS*Var/Const_rad_a, 0.25 ) );  break;
         case HELM_MODE_PRES : Temp_IG = fmin( Var/(Dens_CGS*NkB), pow( 3.0*Var/Const_rad_a,      0.25 ) );  break;
         default             : Temp_IG = 1.0e9;                                                                break;
      }
   }

   double lTemp = fmin(  fmax( log10(Temp_IG), lTemp_Lo ), lTemp_Hi  );
   double lo    = lTemp_Lo;
   double hi    = lTemp_Hi;
   double lTemp_Eval;
   bool   Converged = false;


// 2-2. safeguarded Newton-Raphson iteration
   for (int it=0; it<MaxIter; it++)
   {
      const double Temp = pow( 10.0, lTemp );
      double res, dres_dlT;

      Helm_eos_DensTemp( Out, Dens_CGS, Temp, Ye, abar, zbar, imax, jmax,
                         helmholtz_table, helmholtz_dd, helmholtz_dt, helm_dens, helm_temp );
      lTemp_Eval = lTemp;

//    residuals in log10(energy/pressure) and in entropy and their derivatives with respect to log10(T)
      switch ( keymode )
      {
         case HELM_MODE_ENGY :
            res       = log10( Out[HELM_DT_ENER]/Var );
            dres_dlT  = Out[HELM_DT_DEDT]*Temp/Out[HELM_DT_ENER];
            Converged = ( fabs(res) < rfeps/ln10 );
            break;

         case HELM_MODE_PRES :
            res       = log10( Out[HELM_DT_PRES]/Var );
            dres_dlT  = Out[HELM_DT_DPDT]*Temp/Out[HELM_DT_PRES];
            Converged = ( fabs(res) < rfeps/ln10 );
            break;

         case HELM_MODE_ENTR :
            res       = Out[HELM_DT_ENTR] - Var;
            dres_dlT  = Out[HELM_DT_DSDT]*Temp*ln10;
            Converged = ( fabs(res) < rfeps*fabs(Var) );
            break;

         default :
            return HELM_ERR_INPUT;
      }

      if ( Converged )  break;

//    update the bracket and stop if it collapses (e.g., the target lies outside the table)
      if ( res > 0.0 )  hi = lTemp;
      else              lo = lTemp;

      if ( hi - lo < dlT_Min )   break;

//    Newton step or bisection if the step leaves the bracket (also catch NaN)
      const double lTemp_New = lTemp - res/dres_dlT;

      lTemp = (  lTemp_New > lo  &&  lTemp_New < hi  ) ? lTemp_New : 0.5*( lo + hi );
   }

   *Temp_Kelv = pow( 10.0, lTemp_Eval );

   if ( Converged )  return HELM_ERR_NONE;

// the bracket collapses --> the target lies outside the table or the root is found to machine precision
   if ( hi - lo < dlT_Min )
   {
      if ( lTemp_Eval - lTemp_Lo < 2.0*dlT_Min )   return HELM_ERR_BELOW;
      if ( lTemp_Hi - lTemp_Eval < 2.0*dlT_Min )   return HELM_ERR_ABOVE;
                                                   return HELM_ERR_NONE;
   }

   return HELM_ERR_NOCONV;

} // FUNCTION : Helm_eos_FindTemp
#endif // #if ( EOS == EOS_HELMHOLTZ )




//-----------------------------------------------------------------------------------------------
// Function    :  hermite_poly
// Description :  Quintic and cubic Hermite basis functions and their derivatives
//
// Note        :  1. Statement functions psi0/1/2 (quintic) and xpsi0/1 (cubic) of the Helmholtz EoS
//                   of Timmes & Swesty (2000)
//                   --> psi0/psi1/psi2 are the basis functions of the value/first derivative/second
//                       derivative at a node
//                2. Invoked by Helm_eos_DensTemp()
//                   --> The basis functions of the right node are obtained with 1-z, and the caller
//                       flips the sign of the odd ones
//                   --> The caller multiplies them by the powers of the grid spacing
//
// Parameter   :  z         : Normalized distance from the left node in [0, 1]
//                TargetIdx : Basis function to be returned (see PSI0 ... XDPSI1 in HelmholtzEoS.h)
//                            --> PSI*  : quintic basis functions
//                                XPSI* : cubic   basis functions
//                                D/DD  : their first/second derivatives with respect to z
//
// Return      :  Value of the basis function (0.0 for an unknown TargetIdx)
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
double hermite_poly( const double z, const int TargetIdx )
{

   double res = 0.0;
   switch ( TargetIdx )
   {
   case PSI0   :
      res = CUBE( z ) * ( z * (-6.0 * z + 15.0) - 10.0 ) + 1.0;
      break;

   case DPSI0  :
      res = SQR( z ) * ( z * (-30.0 * z + 60.0 ) - 30.0 );
      break;

   case DDPSI0 :
      res = z * ( z * ( -120.0*z + 180.0 ) -60.0 );
      break;

   case PSI1:
      res = z * ( SQR( z ) * ( z * ( -3.0*z + 8.0 ) - 6.0 ) + 1.0 );
      break;

   case DPSI1  :
      res = SQR( z ) * ( z * ( -15.0*z + 32.0 ) - 18.0 ) + 1.0;
      break;

   case DDPSI1 :
      res = z * ( z * (-60.0*z + 96.0 ) - 36.0 );
      break;

   case PSI2   :
      res = 0.5 * SQR( z ) * ( z * ( z * ( -z + 3.0 ) - 3.0 ) + 1.0 );
      break;

   case DPSI2  :
      res = 0.5 * z * ( z * ( z * ( -5.0*z + 12.0 ) - 9.0 ) + 2.0 );
      break;

   case DDPSI2 :
      res = 0.5 * ( z * ( z * ( -20.0*z + 36.0 ) - 18.0 ) + 2.0 );
      break;

   case XPSI0  :
      res = SQR( z ) * ( 2.0*z - 3.0 ) + 1.0;
      break;

   case XDPSI0 :
      res = z * ( 6.0*z - 6.0 );
      break;

   case XPSI1  :
      res = z * ( z * ( z - 2.0 ) + 1.0 );
      break;

   case XDPSI1 :
      res = z * ( 3.0*z - 4.0 ) + 1.0;
      break;
   }

   return res;

} // FUNCTION : hermite_poly



//-----------------------------------------------------------------------------------------------
// Function    :  biquintic_h5
// Description :  Biquintic Hermite interpolation of the Helmholtz free energy table
//
// Note        :  1. Statement function h5 of the Helmholtz EoS of Timmes & Swesty (2000)
//                2. Invoked by Helm_eos_DensTemp()
//                3. fi[] stores the free energy f and its derivatives at the four corners of the table cell
//                   --> fi[4*k + 2*j + i]: i/j = 0/1 for the left/right node in density (Ye*rho)/temperature
//                                          k   = 0-8 for f, f_T, f_TT, f_d, f_dd, f_dT, f_ddT, f_dTT, f_ddTT
//                4. Passing the derivatives of the basis functions instead of the basis functions themselves
//                   gives the derivatives of the free energy
//
// Parameter   :  fi               : Free energy and its derivatives at the corners (see the Note above)
//                w0t,  w1t,  w2t  : Quintic basis functions in temperature of the left  node
//                                   (see hermite_poly()) multiplied by the powers of the grid spacing
//                w0mt, w1mt, w2mt : Same as w0t, w1t, w2t but of the right node
//                w0d,  w1d,  w2d  : Same as w0t, w1t, w2t but in density
//                w0md, w1md, w2md : Same as w0d, w1d, w2d but of the right node
//
// Return      :  Interpolated value
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
double biquintic_h5( const double *fi,  const double w0t,  const double w1t,
                     const double w2t,  const double w0mt, const double w1mt,
                     const double w2mt, const double w0d,  const double w1d,
                     const double w2d,  const double w0md, const double w1md,
                     const double w2md )
{

   double res = 0.0;

   res = fi[0 ] * w0d * w0t   + fi[1 ] * w0md * w0t
       + fi[2 ] * w0d * w0mt  + fi[3 ] * w0md * w0mt
       + fi[4 ] * w0d * w1t   + fi[5 ] * w0md * w1t
       + fi[6 ] * w0d * w1mt  + fi[7 ] * w0md * w1mt
       + fi[8 ] * w0d * w2t   + fi[9 ] * w0md * w2t
       + fi[10] * w0d * w2mt  + fi[11] * w0md * w2mt
       + fi[12] * w1d * w0t   + fi[13] * w1md * w0t
       + fi[14] * w1d * w0mt  + fi[15] * w1md * w0mt
       + fi[16] * w2d * w0t   + fi[17] * w2md * w0t
       + fi[18] * w2d * w0mt  + fi[19] * w2md * w0mt
       + fi[20] * w1d * w1t   + fi[21] * w1md * w1t
       + fi[22] * w1d * w1mt  + fi[23] * w1md * w1mt
       + fi[24] * w2d * w1t   + fi[25] * w2md * w1t
       + fi[26] * w2d * w1mt  + fi[27] * w2md * w1mt
       + fi[28] * w1d * w2t   + fi[29] * w1md * w2t
       + fi[30] * w1d * w2mt  + fi[31] * w1md * w2mt
       + fi[32] * w2d * w2t   + fi[33] * w2md * w2t
       + fi[34] * w2d * w2mt  + fi[35] * w2md * w2mt;


   return res;

} // FUNCTION : biquintic_h5



//-----------------------------------------------------------------------------------------------
// Function    :  bicubic_h3
// Description :  Bicubic Hermite interpolation of the tables of the Helmholtz EoS other than the free energy
//
// Note        :  1. Statement function h3 of the Helmholtz EoS of Timmes & Swesty (2000)
//                2. Invoked by Helm_eos_DensTemp() for the pressure derivative dP/d(Ye*rho) and the electron
//                   chemical potential
//                3. fi[] stores a variable g and its derivatives at the four corners of the table cell
//                   --> fi[4*k + 2*j + i]: i/j = 0/1 for the left/right node in density (Ye*rho)/temperature
//                                          k   = 0-3 for g, g_T, g_d, g_dT
//
// Parameter   :  fi         : Variable and its derivatives at the corners (see the Note above)
//                w0t,  w1t  : Basis functions in temperature of the left node (see hermite_poly())
//                             multiplied by the powers of the grid spacing
//                w0mt, w1mt : Same as w0t, w1t but of the right node
//                w0d,  w1d  : Same as w0t, w1t but in density
//                w0md, w1md : Same as w0d, w1d but of the right node
//
// Return      :  Interpolated value
//-----------------------------------------------------------------------------------------------
GPU_DEVICE
double bicubic_h3( const double *fi,  const double w0t,  const double w1t,
                   const double w0mt, const double w1mt, const double w0d,
                   const double w1d,  const double w0md, const double w1md )
{

    double res = 0.0;
    const double wd[2]  = { w0d,  w1d  };
    const double wmd[2] = { w0md, w1md };
    const double wt[2]  = { w0t,  w1t  };
    const double wmt[2] = { w0mt, w1mt };

    int idx = 0;
    for (int i=0; i<2; i++)
    for (int j=0; j<2; j++) {{
      res += fi[idx++] * wd [i] * wt [j]; // fi[x] * wd  * wt
      res += fi[idx++] * wmd[i] * wt [j]; // fi[x] * wmd * wt
      res += fi[idx++] * wd [i] * wmt[j]; // fi[x] * wd  * wmt
      res += fi[idx++] * wmd[i] * wmt[j]; // fi[x] * wmd * wmt
   }}


   return res;

} // FUNCTION : bicubic_h3



#endif // #if ( MODEL == HYDRO  &&  ( EOS == EOS_HELMHOLTZ  ||  defined HYBRID_EOS ) )
