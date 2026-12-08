import numpy as np
import xarray as xr
import sqlite3
import config
import pandas as pd
import os
from time import perf_counter

# --------------------------------------------------------------------------- #
#  Affichage terminal (couleurs ANSI)
#  Mets USE_COLOR = False si ton terminal affiche des caractères bizarres.
# --------------------------------------------------------------------------- #
USE_COLOR = True
_RESET = "\033[0m" if USE_COLOR else ""
_BOLD = "\033[1m" if USE_COLOR else ""
_CYAN = "\033[1;36m" if USE_COLOR else ""
_DIM = "\033[2m" if USE_COLOR else ""
# une couleur par variable (codes ANSI 256), attribuée selon la position dans la liste
_PALETTE = [196, 208, 220, 118, 46, 49, 51, 33, 99, 201, 213, 172, 245, 141, 80, 160]


def _color(i):
    return f"\033[38;5;{_PALETTE[i % len(_PALETTE)]}m" if USE_COLOR else ""


def _fmt(v):
    if isinstance(v, (int, np.integer)):
        return str(v)
    try:
        return f"{float(v):.6g}"
    except (TypeError, ValueError):
        return str(v)


def _section(msg):
    """Titre d'une grande étape."""
    print(f"\n{_CYAN}=== {msg} ==={_RESET}", flush=True)


def _info(msg):
    """Ligne d'information secondaire."""
    print(f"{_DIM}  {msg}{_RESET}", flush=True)


def _print_variables(title, names, values, inline=False):
    """Affiche chaque variable avec sa propre couleur.
    inline=False : une variable par ligne ; inline=True : tout sur une seule ligne."""
    if inline:
        txt = "  ".join(f"{_color(i)}{n}={_fmt(v)}{_RESET}" for i, (n, v) in enumerate(zip(names, values)))
        print(f"{_BOLD}{title}{_RESET} {txt}", flush=True)
    else:
        print(f"{_BOLD}{title}{_RESET}", flush=True)
        for i, (n, v) in enumerate(zip(names, values)):
            print(f"  {_color(i)}{n:<16}{_RESET} {_color(i)}{_fmt(v)}{_RESET}", flush=True)


# if there is a _ in the name of the function it's because it is not meant to be used outside of the class, it's a private function

class ProcessVariable:
    def __init__(self, model, exp):
        #experiment parameters
        self.model = model
        self.exp = exp

        _section(f"Initialisation : {self.model} / {self.exp}")

        # ---- paths : tout est défini ici, une seule fois ---- #
        self.path_out_simu = f"{config.PATH_OUT}/{self.model}/{self.exp}"
        self.path_time_series = f"{self.path_out_simu}/Time_series"
        self.path_spatial = f"{self.path_out_simu}/Spatial"

        # bases spatiales (2D, avec coordonnées)
        self.db_ant = f"{self.path_spatial}/DataBase_{self.model}_{self.exp}_ant.db"
        self.db_basin = f"{self.path_spatial}/{self.model}_{self.exp}_by_basin.db"
        self.db_significant = f"{self.path_spatial}/{self.model}_{self.exp}_basin_significant_points.db"

        # bases de séries temporelles
        self.db_time_series = f"{self.path_time_series}/{self.model}_{self.exp}_time_series_ant.db"
        self.db_time_series_basin = f"{self.path_time_series}/{self.model}_{self.exp}_time_series_by_basin.db"
        self.db_time_series_significant = f"{self.path_time_series}/{self.model}_{self.exp}_time_series_basin_significant_points.db"

        # base BedMachine : commune à tous les modèles, donc hors du dossier de la simulation
        self.db_bedmachine = f"{config.PATH_OUT}/BedMachine_basin.db"

        _info(f"Dossier de sortie : {self.path_out_simu}")

        # open the files for the variables
        self.ds_ligroundf = self._open_file("ligroundf")
        self.ds_libmassbffl = self._open_file("libmassbffl")
        self.ds_acabf = self._open_file("acabf")
        self.ds_thickness = self._open_file("lithk")
        self.ds_base = self._open_file("base")
        self.ds_drag = self._open_file("strbasemag")
        self.ds_vx = self._open_file("xvelmean")
        self.ds_vy = self._open_file("yvelmean")
        self.ds_surface = self._open_file("orog")
        self.ds_bed = self._open_file("topg")
        #self.ds_orog = self._open_file("orog")

        #bedmachine and basin dataset
        _info(f"Ouverture bassins    : {config.BASINS_PATH}")
        self.basins = xr.open_dataset(config.BASINS_PATH)
        _info(f"Ouverture BedMachine : {config.BEDMACHINE_PATH}")
        self.bed = xr.open_dataset(config.BEDMACHINE_PATH)
        _info(f"Ouverture BedMachine (flux) : {config.BEDMACHINE_IF_PATH}")
        self.bed_flux = xr.open_dataset(config.BEDMACHINE_IF_PATH)

        sizes = self.ds_ligroundf.sizes
        _info(f"Simulation : {sizes.get('time')} pas de temps, grille x={sizes.get('x')} y={sizes.get('y')}")

    def _create_path(self):
        """
        Create the structure for a given model and experience
        """

        if not os.path.exists(self.path_out_simu):
            os.makedirs(self.path_out_simu)
            _info(f"Dossier créé : {self.path_out_simu}")

        if not os.path.exists(self.path_time_series):
            os.makedirs(self.path_time_series)
            _info(f"Dossier créé : {self.path_time_series}")

        if not os.path.exists(self.path_spatial):
            os.makedirs(self.path_spatial)
            _info(f"Dossier créé : {self.path_spatial}")

    def _reso(self, mask):
        mask_x = mask.x
        x1 = mask_x.isel(x=1)
        x2 = mask_x.isel(x=0)
        reso = x1 - x2
        return reso.values
        

    def _grid(self, mask, reso = 4):
        """
        Regrid the dataset to 4x4 regular grid using nearest method
        """

        if self._reso(mask) != 4000:
            ref_grid_data = xr.open_dataset(f'{config.PATH_DATA}/grid4x4.nc')
            ref_grid = ref_grid_data.grounding_mask
            mask_interp = mask.interp(x = ref_grid.x, y = ref_grid.y, method='nearest')
        else:
            mask_interp = mask

        return mask_interp

    def _open_file(self, variable):
        """
        Open file based on the patern of ISMIP6 output
        """
        if variable == 'ligroundf':
            path_data = f'{config.PATH_IF}/{variable}_{self.model}_{self.exp}_new.nc'
        else:
            path_data = f'{config.PATH_SIMU}/{self.model}/{self.exp}/{variable}_AIS_{self.model}_{self.exp}.nc'

        _info(f"Ouverture {variable:<12}: {path_data}")
        data = xr.open_dataset(path_data, decode_times=False) 
        return data

    def _get_important_cell_for_BedMachine(self):
        """
        Compute point with significant ice flux for each basin;
        Significant beeing greater than mean_value + 0.5*std_value
        """
        _section("BedMachine : points significatifs par bassin")
        t_start = perf_counter()

        conn = sqlite3.connect(self.db_bedmachine)
        

        for basin_id in range(0, config.N_BASINS):
            mask = xr.where(self.basins.Basin_ID == basin_id,1,np.nan)
            bed_basin = mask * self.bed_flux.ligroundf
            data = np.abs(bed_basin)

            data = xr.where(data > 0,data * config.RHO_ICE / 1e12,np.nan) #to Gt/yr

            mean_val = float(np.nanmean(data))
            std_val = float(np.nanstd(data))
            threshold = mean_val + 0.5 * std_val

            # Points significatifs
            important = xr.where(data > threshold,data,np.nan)
            important_points = (important.stack(points=important.dims).dropna("points"))

            points_df = pd.DataFrame({
                "x": important_points["x"].values,
                "y": important_points["y"].values,
                "flux": important_points.values, #Gt/yr
            })
            points_df.to_sql(f"basin_{basin_id}", conn, if_exists="replace", index=False)
            conn.commit()
            _info(f"bassin {basin_id:2d} : seuil = {threshold:.4g} Gt/yr -> {len(points_df)} points significatifs")
        
        conn.close()
        _info(f"BedMachine terminé en {perf_counter() - t_start:.1f} s -> {self.db_bedmachine}")
    
    def _slc_computation(self, thickness, base, cell_area:float):
        """
        Compute the sea level change (SLC) contributions from Antarctic ice sheet mass change.
        Based on the method described in Goelzer et al. (2020).

        thickness, base : xr.DataArray (time, y, x), ex. self.ds_thickness.lithk et self.ds_base.base
        """
        H_ds = thickness
        B_ds = base
        A = cell_area
        
        n_time = len(thickness.time)
        Vaf = np.empty(n_time)
        Vpov = np.empty(n_time)
        Vden = np.empty(n_time)
    
        for t in range(n_time):
            H = H_ds.isel(time=t).values
            B = B_ds.isel(time=t).values
    
            h_af = H + np.minimum(np.nanmin(B), 0.0) * (config.RHO_OCEAN / config.RHO_ICE)  # Eq. 1 integrand
            Vaf[t] = np.nansum(h_af * A)
            Vpov[t] = np.nansum(np.maximum(-B, 0.0) * A)   # Eq. 8
            Vden[t] = np.nansum(H * (config.RHO_ICE / config.RHO_WATER - config.RHO_ICE / config.RHO_OCEAN) * A)  # Eq. 10

        SLE_af = (Vaf / config.A_OCEAN) * (config.RHO_ICE / config.RHO_OCEAN)
        SLE_pov = Vpov / config.A_OCEAN
        SLE_den = Vden / config.A_OCEAN
    
        SLC_af = -(SLE_af - SLE_af[0])
        SLC_pov = -(SLE_pov - SLE_pov[0])
        SLC_den = -(SLE_den - SLE_den[0])
        SLC_corr = SLC_af + SLC_pov + SLC_den

        return SLC_af, SLC_pov, SLC_den, SLC_corr

    def _compute_viscosity_buttressing_grid(self, vx_m, vy_m, thick_g, nx_g, ny_g, vx_g, vy_g):
        """
        Computes viscosity, buttressing and normal velocity, 
        Viscosity reconstruction based on Milstein et al. (2022)
        Buttressing reconstruction based on Pollard et deConto 2020

        vx_m, vy_m : native-grid velocity components (masked)
        thick_g    : thickness already regridded to the target resolution
        nx_g, ny_g : unit velocity direction components, already regridded
        vx_g, vy_g : velocity components, already regridded

        Returns
        -------
        mu_g, b_g, vn_g : xr.DataArray on the target (regridded) grid
        """

        dudx = vx_m.differentiate("x")
        dvdy = vy_m.differentiate("y")
        dudy = vx_m.differentiate("y")
        dvdx = vy_m.differentiate("x")

        dudx_g = self._grid(dudx)
        dvdy_g = self._grid(dvdy)
        dudy_g = self._grid(dudy)
        dvdx_g = self._grid(dvdx)

        # strain rate tensor
        exx = dudx_g
        eyy = dvdy_g
        exy = 0.5 * (dudy_g + dvdx_g)
        strain_rate = np.sqrt(0.5 * (exx**2 + eyy**2) + exy**2)
        deviatic_stress = 0.25 * config.RHO_ICE * config.GRAVITY * thick_g
        mu_g = (strain_rate / deviatic_stress**config.GLEN_N)**config.EXPOS

        G = config.RHO_ICE * (1.0 - config.RHO_ICE / config.RHO_WATER) * config.GRAVITY
        visco = 0.5 * mu_g * strain_rate**((1 - config.GLEN_N) / config.GLEN_N)

        N = 2 * visco * (
            (2 * dudx_g + dvdy_g) * nx_g**2
            + (dudy_g + dvdx_g) * nx_g * ny_g
            + (2 * dvdy_g + dudx_g) * ny_g**2
        )
        b_n_g = N / (G * thick_g * 0.5)
        b_g = b_n_g.clip(min=0, max=1)

        vn_g = (vx_g * nx_g + vy_g * ny_g) * config.SEC_PER_YEAR

        return mu_g, b_g, vn_g

    def get_gl_cell_antarctica(self):
        """For each model and experiment select the variable at the gourding line cells accross all antactica and save it in a sqlite file"""
        _section("Spatial 1/3 : cellules de la ligne d'ancrage (Antarctique)")
        t_start = perf_counter()
        conn = sqlite3.connect(self.db_ant)
        cursor = conn.cursor()

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS flux_data (
            x                REAL,
            y                REAL,
            time             INTEGER,
            flux             REAL,
            thickness        REAL,
            velocity         REAL,
            drag             REAL,
            surface          REAL,
            base             REAL,
            bed              REAL,
            R_drag           REAL,
            driving_stress   REAL,
            slope_flux       REAL,
            viscosity        REAL,
            buttressing      REAL,
            velocity_normal  REAL
        );
        """)
        conn.commit()

        _info(f"Écriture dans : {self.db_ant}")
        
        ligroundf_ds = self.ds_ligroundf
        thick_ds = self.ds_thickness
        vx_ds   = self.ds_vx
        vy_ds   = self.ds_vy
        drag_ds = self.ds_drag
        base_ds  = self.ds_base
        bed_ds  = self.ds_bed
        surf_ds = self.ds_surface

        n_times = len(ligroundf_ds.time)
        _info(f"{n_times} pas de temps à traiter")

        # noms des colonnes enregistrées (même ordre que `cols` plus bas)
        gl_names = ["x", "y", "time", "flux", "thickness", "velocity", "drag",
                    "surface", "base", "bed", "R_drag", "driving_stress",
                    "slope_flux", "viscosity", "buttressing", "velocity_normal"]
        first_year_printed = False

        for t in range(n_times):
            flux = ligroundf_ds.ligroundf.isel(time=t)
            thick = thick_ds.lithk.isel(time=t)
            vx   = vx_ds.xvelmean.isel(time=t)
            vy   = vy_ds.yvelmean.isel(time=t)
            drag = drag_ds.strbasemag.isel(time=t)
            bed  = bed_ds.topg.isel(time=t)
            surf = surf_ds.orog.isel(time=t)
            base = base_ds.base.isel(time=t)

            # --- masks --- verifier que ça marche bien surtout pour la viscosité et le buttressing
            mask  = np.isfinite(flux)
            vx_m  = xr.where(mask & np.isfinite(vx),   vx,   0)
            vy_m  = xr.where(mask & np.isfinite(vy),   vy,   0)
            thick = xr.where(mask & np.isfinite(thick),  thick,  0)
            drag_m = xr.where(mask & np.isfinite(drag), drag,  0)
            surf_m = xr.where(mask & np.isfinite(surf), surf,  0)
            base_m = xr.where(mask & np.isfinite(base), base,  0)
            bed_m  = xr.where(mask & np.isfinite(bed),  bed,   0)

            velocity  = np.sqrt(vx_m**2 + vy_m**2)

            # surface slope & driving stress
            dsdx = surf_m.differentiate("x")
            dsdy = surf_m.differentiate("y")
            vel  = velocity.where(velocity > 0)
            nx_v = vx_m / vel
            ny_v = vy_m / vel
            slope_flux = dsdx * nx_v + dsdy * ny_v
            tau_d  = config.RHO_ICE * config.GRAVITY * thick * slope_flux
            R_drag = drag_m / tau_d.where(tau_d != 0)

            # regrid
            flux_g  = self._grid(flux)
            vel_g   = self._grid(velocity)
            thick_g = self._grid(thick)
            drag_g  = self._grid(drag_m)
            bed_g   = self._grid(bed_m)
            surf_g  = self._grid(surf_m)
            base_g  = self._grid(base_m)
            sf_g    = self._grid(slope_flux)
            tau_g   = self._grid(tau_d)
            R_g     = self._grid(R_drag)
            vx_g    = self._grid(vx_m)
            vy_g    = self._grid(vy_m)
            nx_g    = self._grid(nx_v)
            ny_g    = self._grid(ny_v)

            # extract GL pixels
            flux_arr = flux_g.values
            ii, jj = np.where((flux_arr != 0) & ~np.isnan(flux_arr))
            if len(ii) == 0:
                _info(f"pas de temps {t + 1}/{n_times} : aucune cellule de ligne d'ancrage, ignoré")
                continue

            x_coords = flux_g.x.values[jj]
            y_coords = flux_g.y.values[ii]

            # -------------------------------------------------------- #
            #  Viscosity / buttressing computed ONCE for the whole      #
            #  grid (vectorized), then simply indexed at the GL pixels  #
            #  just like every other field. No more per-pixel loop.     #
            # -------------------------------------------------------- #
            mu_g, b_g, vn_g = self._compute_viscosity_buttressing_grid(vx_m, vy_m, thick_g, nx_g, ny_g, vx_g, vy_g)

            n = len(ii)
            cols = [
                x_coords.tolist(),
                y_coords.tolist(),
                [int(t)] * n,
                flux_arr[ii, jj].tolist(),
                thick_g.values[ii, jj].tolist(),
                vel_g.values[ii, jj].tolist(),
                drag_g.values[ii, jj].tolist(),
                surf_g.values[ii, jj].tolist(),
                base_g.values[ii, jj].tolist(),
                bed_g.values[ii, jj].tolist(),
                R_g.values[ii, jj].tolist(),
                tau_g.values[ii, jj].tolist(),
                sf_g.values[ii, jj].tolist(),
                mu_g.values[ii, jj].tolist(),
                b_g.values[ii, jj].tolist(),
                vn_g.values[ii, jj].tolist(),
            ]
            records = list(zip(*cols))

            # première année : première cellule enregistrée, toutes les variables
            if not first_year_printed:
                _print_variables(
                    f"[Spatial] première année (pas de temps {t}) : 1re cellule enregistrée, {n} cellules au total",
                    gl_names, records[0])
                first_year_printed = True

            cursor.executemany("""
            INSERT INTO flux_data (
                x, y, time,
                flux, thickness, velocity, drag,
                surface, base, bed,
                R_drag, driving_stress, slope_flux,
                viscosity, buttressing, velocity_normal
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, records)

            conn.commit()
            _info(f"pas de temps {t + 1}/{n_times} : {n} cellules enregistrées")

        # Final commit for the remaining time steps of this experiment
        conn.commit()
        ligroundf_ds.close()

        conn.close()
        _info(f"Antarctique terminé en {perf_counter() - t_start:.1f} s")
        
    def get_gl_cell_basin(self):
        """With the sqlite file of the grounding line cells across antarctica, select the cells for each basin and save it in a sqlite file"""
        _section("Spatial 2/3 : cellules de la ligne d'ancrage par bassin")
        t_start = perf_counter()
        # lecture : base Antarctique ; écriture : base par bassin
        _info(f"Lecture de : {self.db_ant}")
        conn_ant = sqlite3.connect(self.db_ant)
        df = pd.read_sql("SELECT * FROM flux_data", conn_ant)
        conn_ant.close()
        _info(f"{len(df)} lignes lues ({df[['x', 'y']].drop_duplicates().shape[0]} cellules distinctes)")

        _info(f"Écriture dans : {self.db_basin}")
        conn = sqlite3.connect(self.db_basin)
        basin_df = (self.basins.Basin_ID.to_dataframe()
            .reset_index()[["x", "y", "Basin_ID"]]
            .dropna())

        n_before = len(df)
        df = df.merge(basin_df, on=["x", "y"], how="inner")
        n_lost = n_before - len(df)
        _info(f"Jointure avec les bassins : {len(df)} lignes conservées, {n_lost} lignes hors bassin ignorées")

        first_year_printed = False
        for basin_id, df_basin in df.groupby("Basin_ID"):
            table = f"basin_{int(basin_id)}"
            df_out = df_basin.drop(columns="Basin_ID")
            df_out.to_sql(
                table, conn, if_exists="replace", index=False, chunksize=20000)
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_xy ON {table}(x, y)")
            conn.commit()
            _info(f"bassin {int(basin_id):2d} : {len(df_out)} lignes, "
                  f"{df_out[['x', 'y']].drop_duplicates().shape[0]} cellules")

            # première année : première cellule du premier bassin écrit, toutes les variables
            if not first_year_printed:
                first_row = df_out[df_out["time"] == df_out["time"].min()].iloc[0]
                _print_variables(
                    f"[Spatial / bassin {int(basin_id)}] première année : 1re cellule enregistrée",
                    list(df_out.columns), first_row.values)
                first_year_printed = True
        conn.close()
        _info(f"Bassins terminés en {perf_counter() - t_start:.1f} s")

    def get_significant_cell_by_basin(self):
        """Uses BedMachine and Rignot velocities to get the signigicante point by basins across antarctica and select data for those points"""
        _section("Spatial 3/3 : points significatifs par bassin")
        t_start = perf_counter()
        # les deux bases d'entrée doivent exister AVANT de s'y connecter
        # (sqlite3.connect crée un fichier vide, qui passerait ensuite le test os.path.exists)
        if not os.path.exists(self.db_bedmachine):
            _info("Base BedMachine absente : calcul des points significatifs")
            self._get_important_cell_for_BedMachine()
        if not os.path.exists(self.db_basin):
            _info("Base par bassin absente : calcul")
            self.get_gl_cell_basin()

        _info(f"Lecture de : {self.db_bedmachine} et {self.db_basin}")
        _info(f"Écriture dans : {self.db_significant}")

        # une seule connexion par base, ouvertes une fois
        conn_bedmachine = sqlite3.connect(self.db_bedmachine)
        conn_model_exp = sqlite3.connect(self.db_basin)
        conn_model_exp_significant = sqlite3.connect(self.db_significant)

        first_year_printed = False
        try:
            # tables existantes (un bassin sans cellule n'a pas de table)
            tables_bm = {r[0] for r in conn_bedmachine.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            tables_model = {r[0] for r in conn_model_exp.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}

            for basin_id in range(0, config.N_BASINS):
                table = f"basin_{basin_id}"
                if table not in tables_bm or table not in tables_model:
                    _info(f"bassin {basin_id:2d} : ignoré (pas de table BedMachine ou modèle)")
                    continue

                # points significatifs BedMachine du bassin
                points_bm = pd.read_sql_query(f"SELECT x, y FROM {table}", conn_bedmachine)
                points_bm = points_bm.drop_duplicates()

                # toutes les cellules du modèle pour ce bassin (tous les temps)
                query_model_exp = f"""
                    SELECT x, y, time, flux, thickness, velocity, drag, surface, base, bed,
                        R_drag, driving_stress, slope_flux,
                        viscosity, buttressing, velocity_normal
                    FROM {table}
                """
                df_model_exp = pd.read_sql_query(query_model_exp, conn_model_exp)

                # sélection sur le COUPLE (x, y)
                df_significant = df_model_exp.merge(points_bm, on=["x", "y"], how="inner")

                df_significant.to_sql(table, conn_model_exp_significant,
                                    if_exists="replace", index=False)
                _info(f"bassin {basin_id:2d} : {len(points_bm)} points BedMachine, "
                      f"{len(df_model_exp)} lignes modèle -> {len(df_significant)} lignes significatives")

                # première année : première cellule significative du premier bassin non vide
                if not first_year_printed and not df_significant.empty:
                    first_row = df_significant[df_significant["time"] == df_significant["time"].min()].iloc[0]
                    _print_variables(
                        f"[Spatial / points significatifs, bassin {basin_id}] première année : 1re cellule enregistrée",
                        list(df_significant.columns), first_row.values)
                    first_year_printed = True
        finally:
            conn_bedmachine.close()
            conn_model_exp.close()
            conn_model_exp_significant.close()
        _info(f"Points significatifs terminés en {perf_counter() - t_start:.1f} s")

    def get_time_series(self):
        """Process time series for grounding line flux, basal melt, smb and slc across all antarctica and save it in a sqlite file"""
        _section("Série temporelle : Antarctique")
        t_start = perf_counter()
        n_time = len(self.ds_ligroundf.time)
        if self.model == "LSCE_GRISLI" or self.model == "LSCE_GRISLI2":
            n_time = n_time - 1
        time = np.linspace(0, n_time-1, n_time)
        _info(f"{n_time} pas de temps : sommes de ligroundf, libmassbffl, acabf puis calcul du SLC")

        sum_ligroundf = abs(self.ds_ligroundf.ligroundf.sum(['x','y']))
        sum_libmassbffl = abs(self.ds_libmassbffl.libmassbffl.sum(['x','y'])) * config.CONVERT_TO_Gt
        sum_acabf = abs(self.ds_acabf.acabf.sum(['x','y'])) * config.CONVERT_TO_Gt

        

        slc_af, slc_pov, slc_den, slc_corr = self._slc_computation(self.ds_thickness.lithk, self.ds_base.base, config.RESO)

        sum_ligroundf = sum_ligroundf[0:n_time]
        sum_libmassbffl = sum_libmassbffl[0:n_time]
        sum_acabf = sum_acabf[0:n_time]
        slc_af = slc_af[0:n_time]
        slc_pov = slc_pov[0:n_time]
        slc_den = slc_den[0:n_time]
        slc_corr = slc_corr[0:n_time]

        _info(f"Écriture dans : {self.db_time_series}")
        conn_time_series = sqlite3.connect(self.db_time_series)



        points_df = pd.DataFrame({
                "time": time,
                "ligroundf": sum_ligroundf.values,
                "libmassbffl": sum_libmassbffl.values,
                "acabf_Gt_yr": sum_acabf.values,
                "slc_af": slc_af,
                "slc_pov": slc_pov,
                "slc_den": slc_den,
                "slc": slc_corr,
        })

        points_df.to_sql(f"time_series", conn_time_series, if_exists="replace", index=False)
        conn_time_series.close()

        # première et dernière année, toutes les variables
        ts_names = list(points_df.columns)
        _print_variables("[Time series / Antarctique] première année", ts_names, points_df.iloc[0].values)
        _print_variables("[Time series / Antarctique] dernière année", ts_names, points_df.iloc[-1].values)
        _info(f"Série Antarctique terminée en {perf_counter() - t_start:.1f} s")

    def get_time_series_by_basin(self):
        """Process time series for grounding line flux, basal melt, smb and slc across each basin and save it in a sqlite file"""
        _section("Série temporelle : bassin par bassin")
        t_start = perf_counter()
        _info(f"Écriture dans : {self.db_time_series_basin}")
        conn_time_series_by_basin = sqlite3.connect(self.db_time_series_basin)
        for basin_id in range(0, config.N_BASINS):
            mask = xr.where(self.basins.Basin_ID == basin_id,1,np.nan)

            masked_ligroundf = mask * self.ds_ligroundf.ligroundf
            masked_libmassbffl = mask * self.ds_libmassbffl.libmassbffl
            masked_acabf = mask * self.ds_acabf.acabf   
            masked_thickness = mask * self.ds_thickness.lithk
            masked_base = mask * self.ds_base.base

            sum_ligroundf = abs(masked_ligroundf.sum(['x','y']))
            sum_libmassbffl = abs(masked_libmassbffl.sum(['x','y'])) * config.CONVERT_TO_Gt
            sum_acabf = abs(masked_acabf.sum(['x','y'])) * config.CONVERT_TO_Gt

            slc_af, slc_pov, slc_den, slc_corr = self._slc_computation(masked_thickness, masked_base, config.RESO)

            

            time = np.linspace(0, len(sum_ligroundf)-1, len(sum_ligroundf))
            print(time)
            print(len(time))
            if self.model == "LSCE_GRISLI" or self.model == "LSCE_GRISLI2":
                time = time[0:-2]
            sum_ligroundf = sum_ligroundf[0:len(time)]
            sum_libmassbffl = sum_libmassbffl[0:len(time)]
            sum_acabf = sum_acabf[0:len(time)]
            slc_af = slc_af[0:len(time)]
            slc_pov = slc_pov[0:len(time)]
            slc_den = slc_den[0:len(time)]
            slc_corr = slc_corr[0:len(time)]

            points_df = pd.DataFrame({
                    "time": time,
                    "ligroundf": sum_ligroundf.values,
                    "libmassbffl": sum_libmassbffl.values,
                    "acabf_Gt_yr": sum_acabf.values,
                    "slc_af": slc_af,
                    "slc_pov": slc_pov,
                    "slc_den": slc_den,
                    "slc": slc_corr,
            })

            points_df.to_sql(f"basin_{basin_id}", conn_time_series_by_basin, if_exists="replace", index=False)

            # première et dernière année de ce bassin, toutes les variables (une ligne chacune)
            ts_names = list(points_df.columns)
            _print_variables(f"[Time series / bassin {basin_id:2d}] première année :", ts_names,
                             points_df.iloc[0].values, inline=True)
            _print_variables(f"[Time series / bassin {basin_id:2d}] dernière année :", ts_names,
                             points_df.iloc[-1].values, inline=True)
        conn_time_series_by_basin.close()
        _info(f"Séries par bassin terminées en {perf_counter() - t_start:.1f} s")

    def get_time_series_significant_by_basin(self):
        """Process time series for grounding line flux, basal melt, smb and slc on the significant points (BedMachine) of each basin and save it in a sqlite file"""
        _section("Série temporelle : points significatifs par bassin")
        t_start = perf_counter()
        if not os.path.exists(self.db_bedmachine):
            _info("Base BedMachine absente : calcul des points significatifs")
            self._get_important_cell_for_BedMachine()

        _info(f"Lecture de : {self.db_bedmachine}")
        _info(f"Écriture dans : {self.db_time_series_significant}")
        conn_bedmachine = sqlite3.connect(self.db_bedmachine)
        conn_time_series_significant = sqlite3.connect(self.db_time_series_significant)

        grid = self.ds_ligroundf.ligroundf
        res = abs(float(self._reso(grid)))

        try:
            # tables existantes (un bassin sans point significatif n'a pas de table)
            tables_bm = {r[0] for r in conn_bedmachine.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}

            for basin_id in range(0, config.N_BASINS):
                table = f"basin_{basin_id}"
                if table not in tables_bm:
                    _info(f"bassin {basin_id:2d} : ignoré (pas de point significatif)")
                    continue

                # points significatifs BedMachine du bassin -> indices sur la grille du modèle
                points_bm = pd.read_sql_query(f"SELECT x, y FROM {table}", conn_bedmachine).drop_duplicates()
                ix_all = grid.indexes["x"].get_indexer(points_bm["x"].values, method="nearest", tolerance=res / 2)
                iy_all = grid.indexes["y"].get_indexer(points_bm["y"].values, method="nearest", tolerance=res / 2)
                valid = (ix_all >= 0) & (iy_all >= 0)

                # couples (y, x) uniques : évite de compter deux fois une même cellule du modèle
                pairs = np.unique(np.column_stack([iy_all[valid], ix_all[valid]]), axis=0)
                if len(pairs) == 0:
                    _info(f"bassin {basin_id:2d} : aucun point BedMachine sur la grille du modèle, ignoré")
                    continue
                ix = xr.DataArray(pairs[:, 1], dims="points")
                iy = xr.DataArray(pairs[:, 0], dims="points")
                _info(f"bassin {basin_id:2d} : {len(points_bm)} points BedMachine -> {len(pairs)} cellules du modèle")

                # sélection ponctuelle des cellules (pas de masque sur toute la grille)
                sel_ligroundf = self.ds_ligroundf.ligroundf.isel(x=ix, y=iy)
                sel_libmassbffl = self.ds_libmassbffl.libmassbffl.isel(x=ix, y=iy)
                sel_acabf = self.ds_acabf.acabf.isel(x=ix, y=iy)
                sel_thickness = self.ds_thickness.lithk.isel(x=ix, y=iy)
                sel_base = self.ds_base.base.isel(x=ix, y=iy)

                sum_ligroundf = abs(sel_ligroundf.sum("points"))
                sum_libmassbffl = abs(sel_libmassbffl.sum("points")) * config.CONVERT_TO_Gt
                sum_acabf = abs(sel_acabf.sum("points")) * config.CONVERT_TO_Gt

                slc_af, slc_pov, slc_den, slc_corr = self._slc_computation(sel_thickness, sel_base, config.RESO)

                time = np.linspace(0, len(sum_ligroundf)-1, len(sum_ligroundf))
                if self.model == "LSCE_GRISLI" or self.model == "LSCE_GRISLI2":
                    time = time[:-2]
                sum_ligroundf = sum_ligroundf[0:len(time)]
                sum_libmassbffl = sum_libmassbffl[0:len(time)]
                sum_acabf = sum_acabf[0:len(time)]
                slc_af = slc_af[0:len(time)]
                slc_pov = slc_pov[0:len(time)]
                slc_den = slc_den[0:len(time)]
                slc_corr = slc_corr[0:len(time)]
                
                points_df = pd.DataFrame({
                        "time": time,
                        "ligroundf": sum_ligroundf.values,
                        "libmassbffl": sum_libmassbffl.values,
                        "acabf_Gt_yr": sum_acabf.values,
                        "slc_af": slc_af,
                        "slc_pov": slc_pov,
                        "slc_den": slc_den,
                        "slc": slc_corr,
                })

                points_df.to_sql(f"basin_{basin_id}", conn_time_series_significant, if_exists="replace", index=False)

                # première et dernière année de ce bassin, toutes les variables (une ligne chacune)
                ts_names = list(points_df.columns)
                _print_variables(f"[Time series / significatifs, bassin {basin_id:2d}] première année :", ts_names,
                                 points_df.iloc[0].values, inline=True)
                _print_variables(f"[Time series / significatifs, bassin {basin_id:2d}] dernière année :", ts_names,
                                 points_df.iloc[-1].values, inline=True)
        finally:
            conn_bedmachine.close()
            conn_time_series_significant.close()
        _info(f"Séries des points significatifs terminées en {perf_counter() - t_start:.1f} s")

    def run_all(self):
        t_start = perf_counter()
        _section(f"Processing {self.model}_{self.exp}")
        if os.path.exists(f'{config.PATH_SIMU}/{self.model}/{self.exp}/ligroundf_AIS_{self.model}_{self.exp}.nc') and os.path.exists(f'{config.PATH_SIMU}/{self.model}/{self.exp}/orog_AIS_{self.model}_{self.exp}.nc'):
            self._create_path()
            self._get_important_cell_for_BedMachine()
            self.get_gl_cell_antarctica()
            self.get_gl_cell_basin()
            self.get_significant_cell_by_basin()
            self.get_time_series()
            self.get_time_series_by_basin()
            self.get_time_series_significant_by_basin()
            print(f"\n{_CYAN}Processing completed successfully in {perf_counter() - t_start:.1f} s ! ~(°w°~){_RESET}", flush=True)

        else:
            print(f"\nProcessing failed : missing files for {self.model}_{self.exp} ! ~(°w°~){_RESET}", flush=True)
            pass


def do_i_run_it(model, exp, variables=("ligroundf", "orog")):
    """
    True  -> on lance run_all()
    False -> on saute (fichiers d'entrée manquants OU résultats déjà présents)
    """
    run = True

    # 1) fichiers d'entrée : mêmes chemins que ProcessVariable._open_file
    for variable in variables:
        if variable == 'ligroundf':
            p = f'{config.PATH_IF}/{variable}_{model}_{exp}_new.nc'
        else:
            p = f'{config.PATH_SIMU}/{model}/{exp}/{variable}_AIS_{model}_{exp}.nc'
        if not os.path.exists(p):
            print(f"Missing file: {p}", flush=True)
            run = False

    # 2) fichiers résultats : mêmes chemins que dans __init__
    out = f"{config.PATH_OUT}/{model}/{exp}"
    results = [
        f"{out}/Spatial/DataBase_{model}_{exp}_ant.db",
        f"{out}/Spatial/{model}_{exp}_basin.db",
        f"{out}/Spatial/{model}_{exp}_basin_significant_points.db",
        f"{out}/Time_series/{model}_{exp}_time_series.db",
        f"{out}/Time_series/{model}_{exp}_time_series_by_basin.db",
        f"{out}/Time_series/{model}_{exp}_time_series_significant_points.db",
    ]
    if all(os.path.exists(p) for p in results):
        print(f"Results already exist for {model}_{exp}", flush=True)
        run = False

    return run
#run for all models and experiments
vuw = ['VUW_PRISM1', 'VUW_PRISM2']

for simu, nb_exp in config.MODELS.items():
    exp_list = [f'expAE{str(i).zfill(2)}' for i in range(1, nb_exp + 1)]
    if simu == 'UNN_Ua':
        exp_list = [exp for exp in exp_list if exp not in ['expAE24']]
    if simu in vuw:
        exp_list = [exp for exp in exp_list if exp not in ['expAE08', 'expAE09']]
    
    for i, exp in enumerate(exp_list):
        if do_i_run_it(simu, exp):
            Modele = ProcessVariable(simu, exp)
            Modele.run_all()
        else:
            print(f"\nProcessing failed : missing files for {simu}_{exp} ! ~(°w°~){_RESET}", flush=True)
            pass