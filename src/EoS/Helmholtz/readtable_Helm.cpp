#include "GAMER.h"
#include "HelmholtzEoS.h"

#if ( MODEL == HYDRO  &&  ( EOS == EOS_HELMHOLTZ  ||  defined HYBRID_EOS ) )



// global variables storing the Helmholtz EoS table
int     g_helm_imax;
int     g_helm_jmax;

double *g_helmholtz_table = NULL;
double *g_helmholtz_dd    = NULL;
double *g_helmholtz_dt    = NULL;
double *g_helm_dens       = NULL;
double *g_helm_temp       = NULL;




//-------------------------------------------------------------------------------------
// Function    :  Helm_eos_ReadTable
// Description :  Load the Helmholtz EoS table from the disk
//
// Note        :  1. Invoked by EoS_Init_Helmholtz() and EoS_Init_Nuclear() (when enabling HYBRID_EOS)
//                2. Store the table in the global variables g_helm*
//
// Parameter   :  helmeos_table_name : Filename
//
// Return      :  EoS tables
//-------------------------------------------------------------------------------------
void Helm_eos_ReadTable( char *helmeos_table_name )
{

   if ( MPI_Rank == 0 )    Aux_Message( stdout, "%s ...\n", __FUNCTION__ );


   if ( MPI_Rank == 0 )
      Aux_Message( stdout, "   Reading Helmholtz EoS table: %s\n", helmeos_table_name );

// check file existence
   if ( !Aux_CheckFileExist(helmeos_table_name) )
      Aux_Error( ERROR_INFO, "file \"%s\" does not exist !!\n", helmeos_table_name );


// use these macros to allocate and free the tables
// allocate EOS tables and variables
#  define ALLOC_EOS( ptr, size )                                                 \
   {                                                                             \
      ptr = (double *)malloc( size );                                            \
      if ( !ptr )                                                                \
      {                                                                          \
         Aux_Error( ERROR_INFO, "cannot allocate memory for EOS table !!\n" );   \
      }                                                                          \
   }

#  define FREE_AND_NULL( p ) do { free(p); (p) = NULL; } while (0)



// check the runtime parameters
   if ( EoS.Helm_Imax < 2  ||  EoS.Helm_Jmax < 2 )
      Aux_Error( ERROR_INFO, "HELM_IMAX (%d) and HELM_JMAX (%d) must be >= 2 !!\n", EoS.Helm_Imax, EoS.Helm_Jmax );


   FILE *File = fopen( helmeos_table_name, "r" );

   if ( File == NULL )
      Aux_Error( ERROR_INFO, "cannot open the Helmholtz EoS table \"%s\" !!\n", helmeos_table_name );


// set the number of row/column of the Helmholtz EoS table
   g_helm_imax = EoS.Helm_Imax;
   g_helm_jmax = EoS.Helm_Jmax;


// allocate memory for tables
   ALLOC_EOS( g_helmholtz_table, g_helm_imax*g_helm_jmax*HELM_TABLE_NVAR*sizeof(double) );
   ALLOC_EOS( g_helmholtz_dd,    (g_helm_imax-1)*5*sizeof(double)                       );
   ALLOC_EOS( g_helmholtz_dt,    (g_helm_jmax-1)*5*sizeof(double)                       );
   ALLOC_EOS( g_helm_dens,       g_helm_imax*sizeof(double)                             );
   ALLOC_EOS( g_helm_temp,       g_helm_jmax*sizeof(double)                             );


// set up arrays to store the Helmholtz free energy and its derivatives
   double *f, *fd, *ft, *fdd, *ftt, *fdt, *fddt, *fdtt, *fddtt;
   double *dpdf, *dpdfd, *dpdft, *dpdfdt, *ef, *efd, *eft, *efdt, *xf, *xfd, *xft, *xfdt;
   size_t table_size = g_helm_imax * g_helm_jmax * sizeof(double);
   ALLOC_EOS( f,      table_size );   ALLOC_EOS( fd,     table_size );   ALLOC_EOS( ft,     table_size );
   ALLOC_EOS( fdd,    table_size );   ALLOC_EOS( ftt,    table_size );   ALLOC_EOS( fdt,    table_size );
   ALLOC_EOS( fddt,   table_size );   ALLOC_EOS( fdtt,   table_size );   ALLOC_EOS( fddtt,  table_size );
   ALLOC_EOS( dpdf,   table_size );   ALLOC_EOS( dpdfd,  table_size );   ALLOC_EOS( dpdft,  table_size );
   ALLOC_EOS( dpdfdt, table_size );   ALLOC_EOS( ef,     table_size );   ALLOC_EOS( efd,    table_size );
   ALLOC_EOS( eft,    table_size );   ALLOC_EOS( efdt,   table_size );   ALLOC_EOS( xf,     table_size );
   ALLOC_EOS( xfd,    table_size );   ALLOC_EOS( xft,    table_size );   ALLOC_EOS( xfdt,   table_size );

   double *dd_sav, *dd2_sav, *ddi_sav, *dd2i_sav, *dd3i_sav;
   size_t size_i = (g_helm_imax-1) * sizeof(double);
   ALLOC_EOS( dd_sav,   size_i );   ALLOC_EOS( dd2_sav,  size_i );   ALLOC_EOS( ddi_sav,  size_i );
   ALLOC_EOS( dd2i_sav, size_i );   ALLOC_EOS( dd3i_sav, size_i );

   double *dt_sav, *dt2_sav, *dti_sav, *dt2i_sav, *dt3i_sav;
   size_t size_j = (g_helm_jmax-1) * sizeof(double);
   ALLOC_EOS( dt_sav,   size_j );   ALLOC_EOS( dt2_sav,  size_j );   ALLOC_EOS( dti_sav,  size_j );
   ALLOC_EOS( dt2i_sav, size_j );   ALLOC_EOS( dt3i_sav, size_j );


   const double tstp  = (Const_thi - Const_tlo) / (g_helm_jmax - 1);
   const double tstpi = 1.0 / tstp;
   const double dstp  = (Const_dhi - Const_dlo) / (g_helm_imax - 1);
   const double dstpi = 1.0 / dstp;

   for (int j=0; j<g_helm_jmax; j++)
   {
      double tsav = Const_tlo + j*tstp;
      g_helm_temp[j] = pow( 10.0, tsav );
      for (int i=0; i<g_helm_imax; i++)
      {
         double dsav = Const_dlo + i*dstp;
         g_helm_dens[i] = pow( 10.0, dsav );
         if (  fscanf( File, "%lf %lf %lf %lf %lf %lf %lf %lf %lf",
                       &f[i*g_helm_jmax+j],    &fd[i*g_helm_jmax+j],   &ft[i*g_helm_jmax+j],
                       &fdd[i*g_helm_jmax+j],  &ftt[i*g_helm_jmax+j],  &fdt[i*g_helm_jmax+j],
                       &fddt[i*g_helm_jmax+j], &fdtt[i*g_helm_jmax+j], &fddtt[i*g_helm_jmax+j] ) != 9  )
            Aux_Error( ERROR_INFO, "failed to read the free energy table at (i, j) = (%d, %d) in \"%s\" !!\n"
                       "        --> Check HELM_IMAX (%d) and HELM_JMAX (%d)\n",
                       i, j, helmeos_table_name, g_helm_imax, g_helm_jmax );
      }
   }


   for (int j=0; j<g_helm_jmax; j++)
   for (int i=0; i<g_helm_imax; i++)
      if (  fscanf( File, "%lf %lf %lf %lf",
                    &dpdf[i*g_helm_jmax+j], &dpdfd[i*g_helm_jmax+j], &dpdft[i*g_helm_jmax+j], &dpdfdt[i*g_helm_jmax+j] ) != 4  )
         Aux_Error( ERROR_INFO, "failed to read the pressure derivative table at (i, j) = (%d, %d) in \"%s\" !!\n"
                    "        --> Check HELM_IMAX (%d) and HELM_JMAX (%d)\n",
                    i, j, helmeos_table_name, g_helm_imax, g_helm_jmax );

   for (int j=0; j<g_helm_jmax; j++)
   for (int i=0; i<g_helm_imax; i++)
      if (  fscanf( File, "%lf %lf %lf %lf",
                    &ef[i*g_helm_jmax+j], &efd[i*g_helm_jmax+j], &eft[i*g_helm_jmax+j], &efdt[i*g_helm_jmax+j] ) != 4  )
         Aux_Error( ERROR_INFO, "failed to read the chemical potential table at (i, j) = (%d, %d) in \"%s\" !!\n"
                    "        --> Check HELM_IMAX (%d) and HELM_JMAX (%d)\n",
                    i, j, helmeos_table_name, g_helm_imax, g_helm_jmax );

   for (int j=0; j<g_helm_jmax; j++)
   for (int i=0; i<g_helm_imax; i++)
      if (  fscanf( File, "%lf %lf %lf %lf",
                    &xf[i*g_helm_jmax+j], &xfd[i*g_helm_jmax+j], &xft[i*g_helm_jmax+j], &xfdt[i*g_helm_jmax+j] ) != 4  )
         Aux_Error( ERROR_INFO, "failed to read the number density table at (i, j) = (%d, %d) in \"%s\" !!\n"
                    "        --> Check HELM_IMAX (%d) and HELM_JMAX (%d)\n",
                    i, j, helmeos_table_name, g_helm_imax, g_helm_jmax );


// the table must not contain more data than HELM_IMAX*HELM_JMAX entries
   double Dummy;
   if ( fscanf( File, "%lf", &Dummy ) == 1 )
      Aux_Error( ERROR_INFO, "\"%s\" contains more data than expected --> check HELM_IMAX (%d) and HELM_JMAX (%d) !!\n",
                 helmeos_table_name, g_helm_imax, g_helm_jmax );


// calculate the derivatives
   for (int i=0; i<g_helm_imax-1; i++)
   {
      double dd   = g_helm_dens[i+1] - g_helm_dens[i];
      double dd2  = dd * dd;
      double ddi  = 1.0 / dd;
      double dd2i = 1.0 / dd2;
      double dd3i = dd2i * ddi;

      dd_sav  [i] = dd;
      dd2_sav [i] = dd2;
      ddi_sav [i] = ddi;
      dd2i_sav[i] = dd2i;
      dd3i_sav[i] = dd3i;
   }

   for (int j=0; j<g_helm_jmax-1; j++)
   {
      double dth  = g_helm_temp[j+1] - g_helm_temp[j];
      double dt2  = dth * dth;
      double dti  = 1.0/dth;
      double dt2i = 1.0/dt2;
      double dt3i = dt2i * dti;

      dt_sav  [j] = dth;
      dt2_sav [j] = dt2;
      dti_sav [j] = dti;
      dt2i_sav[j] = dt2i;
      dt3i_sav[j] = dt3i;
   }


// store the variables
   for (int i=0; i<g_helm_imax; i++)
   {
      for (int j=0; j<g_helm_jmax; j++)
      {
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 0  ] = f     [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 1  ] = fd    [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 2  ] = ft    [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 3  ] = fdd   [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 4  ] = ftt   [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 5  ] = fdt   [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 6  ] = fddt  [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 7  ] = fdtt  [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 8  ] = fddtt [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 9  ] = dpdf  [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 10 ] = dpdfd [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 11 ] = dpdft [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 12 ] = dpdfdt[i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 13 ] = ef    [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 14 ] = efd   [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 15 ] = eft   [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 16 ] = efdt  [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 17 ] = xf    [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 18 ] = xfd   [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 19 ] = xft   [i*g_helm_jmax + j];
         g_helmholtz_table[ ( i*g_helm_jmax*HELM_TABLE_NVAR) + (j*HELM_TABLE_NVAR) + 20 ] = xfdt  [i*g_helm_jmax + j];
      }
   }

   for (int i=0; i<g_helm_imax-1; i++)
   {
      g_helmholtz_dd[ i*5 + 0 ] = dd_sav  [i];
      g_helmholtz_dd[ i*5 + 1 ] = dd2_sav [i];
      g_helmholtz_dd[ i*5 + 2 ] = ddi_sav [i];
      g_helmholtz_dd[ i*5 + 3 ] = dd2i_sav[i];
      g_helmholtz_dd[ i*5 + 4 ] = dd3i_sav[i];
   }

   for (int j=0; j<g_helm_jmax-1; j++)
   {
      g_helmholtz_dt[ j*5 + 0 ] = dt_sav  [j];
      g_helmholtz_dt[ j*5 + 1 ] = dt2_sav [j];
      g_helmholtz_dt[ j*5 + 2 ] = dti_sav [j];
      g_helmholtz_dt[ j*5 + 3 ] = dt2i_sav[j];
      g_helmholtz_dt[ j*5 + 4 ] = dt3i_sav[j];
   }


// free memory
   FREE_AND_NULL( f        ); FREE_AND_NULL( fd       ); FREE_AND_NULL( ft      );
   FREE_AND_NULL( fdd      ); FREE_AND_NULL( ftt      ); FREE_AND_NULL( fdt     );
   FREE_AND_NULL( fddt     ); FREE_AND_NULL( fdtt     ); FREE_AND_NULL( fddtt   );
   FREE_AND_NULL( dpdf     ); FREE_AND_NULL( dpdfd    ); FREE_AND_NULL( dpdft   );
   FREE_AND_NULL( dpdfdt   ); FREE_AND_NULL( ef       ); FREE_AND_NULL( efd     );
   FREE_AND_NULL( eft      ); FREE_AND_NULL( efdt     ); FREE_AND_NULL( xf      );
   FREE_AND_NULL( xfd      ); FREE_AND_NULL( xft      ); FREE_AND_NULL( xfdt    );

   FREE_AND_NULL( dd_sav   ); FREE_AND_NULL( dd2_sav  ); FREE_AND_NULL( ddi_sav );
   FREE_AND_NULL( dd2i_sav ); FREE_AND_NULL( dd3i_sav );
   FREE_AND_NULL( dt_sav   ); FREE_AND_NULL( dt2_sav  ); FREE_AND_NULL( dti_sav );
   FREE_AND_NULL( dt2i_sav ); FREE_AND_NULL( dt3i_sav );


// close the file
   fclose( File );


   if ( MPI_Rank == 0 )    Aux_Message( stdout, "%s ... done\n", __FUNCTION__ );

} // FUNCTION : Helm_eos_ReadTable



//-------------------------------------------------------------------------------------
// Function    :  Helm_eos_FreeTable
// Description :  Free the Helmholtz EoS table
//
// Note        :  1. Invoked by EoS_End_Helmholtz() and EoS_End_Nuclear() (when enabling HYBRID_EOS)
//
// Parameter   :  None
//
// Return      :  None
//-------------------------------------------------------------------------------------
void Helm_eos_FreeTable()
{

   free( g_helmholtz_table ); g_helmholtz_table = NULL;
   free( g_helmholtz_dd    ); g_helmholtz_dd    = NULL;
   free( g_helmholtz_dt    ); g_helmholtz_dt    = NULL;
   free( g_helm_dens       ); g_helm_dens       = NULL;
   free( g_helm_temp       ); g_helm_temp       = NULL;

} // FUNCTION : Helm_eos_FreeTable



#endif // #if ( MODEL == HYDRO  &&  ( EOS == EOS_HELMHOLTZ  ||  defined HYBRID_EOS ) )
