import os
import argparse
import logging
import numpy as np
import pandas as pd
import rasterio
from datetime import datetime
from pylamap.utils_common import int_or_none, str_to_none, str2bool
from pylamap.dataset import LAMAPDataLoader
from pylamap.metrics import compute_metrics

logger = logging.getLogger(__name__)


def parse_feature_scales(value):
    """'auto', 'none', or 'band=factor,band=factor' -> 'auto', None or a dict."""
    if value is None or value.lower() == 'none':
        return None
    if value.lower() == 'auto':
        return 'auto'
    try:
        return {name.strip(): float(factor)
                for name, factor in (item.split('=') for item in value.split(','))}
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--feature_scales takes 'auto', 'none' or 'band=factor,...', got {value!r}")


def main():
    parser = argparse.ArgumentParser(description='Run LAMAP (Numba CPU or JAX GPU/CPU)')
    parser.add_argument('--backend', type=str, default='auto',
                        choices=['auto', 'jax', 'numba', 'cpu', 'gpu'],
                        help='Compute backend: auto (JAX, on a GPU if present, else on the CPU; '
                             'Numba if JAX is not installed), jax, numba. '
                             'cpu and gpu are the former names of numba and JAX on a GPU.')
    parser.add_argument('--period', type=str, default='late_prehistory', help='Period of the data')
    parser.add_argument('--sample_fraction', type=float, default=0.1, help='Fraction of rows to sample')
    parser.add_argument('--sites', type=int_or_none, default=15, help='Number of sites to include')
    parser.add_argument('--combinations', type=int_or_none, default=15, help='Number of site combinations for union probability')
    parser.add_argument('--steps_method', type=str, default='std', help='Method to calculate steps: adaptive, std, conservative')
    parser.add_argument('--steps', type=float, nargs='+', default=None, help='Explicit steps (bandwidths) to use')
    parser.add_argument('--steps_scalar', type=float, default=1.0, help='Scalar for steps calculation if method is std')
    parser.add_argument('--steps_divisor', type=float, default=2.0, help='Divisor for steps calculation if method is quantile')
    parser.add_argument('--dataset', type=str, default='DEM', choices=['DEM', 'landsat'], help='Dataset to use: all, train, test')
    parser.add_argument('--use_historic_data', type=str2bool, default=True)
    parser.add_argument('--weight_fun', type=str_to_none, default=None, choices=[None, 'exponential', 'uniform'],
                        help='Distance weighting: none (default, unweighted as in R), exponential or uniform')
    parser.add_argument('--weight_params', type=float, default=0.5, help='Weight parameters')
    parser.add_argument('--interpolate', type=str2bool, default=True, help='Interpolate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--num_workers', type=int_or_none, default=8, help='Number of workers')
    parser.add_argument('--kfold', type=str2bool, default=False, help='K-Fold cross-validation')
    parser.add_argument('--use_pca', type=str2bool, default=False, help='Compute PCA')
    parser.add_argument('--pca_components', type=int, default=3, help='Number of PCA components')
    parser.add_argument('--discretize_features', type=str2bool, default=True,
                        help='Round feature raster values to integers before use. '
                             'Set to False if --raster_path already holds continuous '
                             'values (e.g. pre-computed PCA scores) — rounding those '
                             'would destroy the components.')
    parser.add_argument('--feature_scales', type=parse_feature_scales, default=None,
                        help="Scale bands before rounding to integers: 'auto' picks a power "
                             "of ten per band whose sd is too small for the integer grid, "
                             "or 'band=factor,...'. Applied to the site samples and the "
                             "raster cells alike, and written to the output's tags. "
                             "Default: none.")
    parser.add_argument('--score', type=str, default='probability',
                        choices=['probability', 'neg_log_complement'],
                        help="What the JAX backend writes per cell: the probability, or "
                             "-log(1 - P), which orders cells as the probability does but does "
                             "not saturate at 1 in float32. Rank by it when many sites support "
                             "a cell (e.g. --sites None). Numba computes in float64 and writes "
                             "the probability only.")
    # No path defaults to a relative "../data/..." — that only ever resolved
    # inside this project's own research layout, and silently pointed a pip
    # install at a directory that doesn't exist. Required, with no default,
    # fails loudly instead. See examples/quickstart.py for a runnable demo
    # that builds its own inputs and calls pylamap.par_lamap_jax directly.
    parser.add_argument('--raster_path', type=str, required=True, help='Path to multi-band raster file')
    parser.add_argument('--label_path', type=str, required=True, help='Path to label raster directory')
    parser.add_argument('--csv_path', type=str, default=None, help='Path to CSV file with knownsite data (R workspace format)')
    parser.add_argument('--meta_patches_path', type=str, default=None, help='Path to meta patches csv file')
    parser.add_argument('--output_dir', type=str, default="./lamap_results/", help='Output directory')
    parser.add_argument('--normalization', type=str_to_none, default=None, choices=[None, 'minmax', 'standard'], help='Normalization method')
    parser.add_argument('--log_space', type=str2bool, default=False, help='Compute in log space')
    args = parser.parse_args()
    # The backends report progress through the `pylamap` loggers.
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Generate timestamp for output filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"{timestamp}_period={args.period}_sites={args.sites}_weightfun={args.weight_fun}_weight={args.weight_params if args.weight_fun else None}_sample_fraction={args.sample_fraction}_PCA={args.use_pca}_interpolate={args.interpolate}_dataset={args.dataset}_seed={args.seed}_steps={args.steps_method}_norm={args.normalization}_lamap.tif")
            
    # None means "take the names and the count from the raster"
    # (LAMAPDataLoader -> pylamap.io.read_band_names), so a stack of any depth
    # works without editing this map. The named lists below exist only where a
    # period adds bands the raster does not describe on its own; a list that is
    # given must have one entry per band or the loader rejects it.
    if args.dataset == 'landsat':
        base_features = [f"landsat_{i}" for i in range(1, 10)]
    else:
        base_features = None
    
    # The late-prehistoric survey uses PCA-reduced covariates
    lprehistoric_features = ["pc1", "pc2", "pc3"]  # PCA components
    
    late_prehistory_features = base_features
    iron_age_archaic_features = base_features        
    if args.use_historic_data:
        # Historic-period rasters carry the base bands plus the road/distance
        # bands named here. `_extend` preserves that naming when a base list is
        # given, and defers to the raster's own band descriptions when it is not.
        def _extend(extra):
            return None if base_features is None else base_features + extra

        achaemenid_hellenistic_features = _extend(["hell_distance_to_road", "Achaemenid_Hellenistic_distance_map"])
        roman_imperial_features = _extend(['hell_distance_to_road', 'roman_distance_to_road', "Roman_Imperial_distance_map"])
        late_antique_features = _extend(["hell_distance_to_road", "roman_distance_to_road", "Late_Antique_distance_map"])
        byzantine_features = _extend(["hell_distance_to_road", "roman_distance_to_road", "Byzantine_distance_map"])
        ottoman_features = _extend(["hell_distance_to_road", "roman_distance_to_road", "Byzantine_distance_map"])
    else:
        achaemenid_hellenistic_features = base_features
        roman_imperial_features = base_features
        late_antique_features = base_features
        byzantine_features = base_features
        ottoman_features = base_features
                    
    period_feature_map = {
        "bronze_age": base_features,
        "lprehistoric": lprehistoric_features,  # PCA-based covariates
        "late_prehistory": late_prehistory_features,
        "iron_age_archaic": iron_age_archaic_features,
        "achaemenid_hellenistic": achaemenid_hellenistic_features,
        "roman_imperial": roman_imperial_features,
        "late_antique": late_antique_features,
        "byzantine": byzantine_features,
        "ottoman": ottoman_features
    }

    # Check if using CSV file directly (R workspace format)
    if args.csv_path is not None and args.feature_scales is not None:
        raise ValueError("--feature_scales needs the dataset loader; a --csv_path table "
                         "is used as it is. Scale the CSV and the raster beforehand.")
    if args.csv_path is not None:
        # Load data directly from CSV like R does
        csv_file = os.path.join(args.csv_path, f"{args.period}_ksite_df.csv")
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"CSV file not found: {csv_file}")
        print(f"Loading knownsite data from CSV: {csv_file}")
        knownsitedf = pd.read_csv(csv_file)
        print(f"Loaded {len(knownsitedf)} rows from CSV")
        print(f"Columns: {knownsitedf.columns.tolist()}")
        print(f"Unique sites: {knownsitedf['id'].nunique()}")
        dataset = None  # No dataset loader needed when using CSV directly
    else:
        if args.meta_patches_path is None:
            raise ValueError(
                "--meta_patches_path is required when --csv_path is not set "
                "(the dataset loader path). Pass --csv_path instead to load "
                "knownsite data directly from a CSV."
            )
        # Use dataset loader (extracts from label TIF)
        dataset = LAMAPDataLoader(
            features=period_feature_map[args.period],
            feature_path=os.path.join(args.raster_path, f"{args.period}_multiband.tif") if args.dataset == 'DEM' else os.path.join(args.raster_path, f"landsat_{args.period}_multiband.tif"),
            label_path=os.path.join(args.label_path, f'{args.period}_labels_radius=295_with_ids.tif'),
            meta_patches_path=os.path.join(args.meta_patches_path, f"{args.period}_{args.dataset}_patches_sitesplit.csv") if args.dataset == 'DEM' else os.path.join(args.meta_patches_path, f"{args.period}_Landsat9_patches_sitesplit.csv"),
            period=args.period,
            dataset=args.dataset,
            kfold=5,
            use_pca=args.use_pca,
            pca_components=args.pca_components,
            normalization=args.normalization,
            discretize_features=args.discretize_features,
            feature_scales=args.feature_scales,
        )
        knownsitedf = None
    
    maxsites = args.sites

    assert maxsites == args.combinations or args.combinations is None, "Number of sites and combinations must be the same or combinations must be None"

    # --- Resolve backend ---
    # JAX is the default: its cost barely depends on k, and in the band
    # benchmark it is at most 1.4x slower than Numba (12 wide-range bands,
    # k = 15), against up to 70x faster elsewhere. Lazy imports keep each
    # backend optional.
    def _resolve_backend(requested):
        if requested in ('numba', 'cpu'):
            return 'numba'
        if requested == 'gpu':
            from pylamap.lamap_jax import detect_backend
            detect_backend('gpu')            # raises when no GPU is visible
            return 'jax'
        try:
            import jax  # noqa: F401
        except ImportError:
            if requested == 'jax':
                raise
            logger.warning("JAX not installed; using the Numba backend.")
            return 'numba'
        return 'jax'

    backend = _resolve_backend(args.backend)
    logger.info(f"Backend: {backend}")
    if backend == 'numba' and args.score != 'probability':
        raise ValueError(f"--score {args.score} is a JAX option; the Numba backend writes the "
                         "probability in float64, which does not saturate.")

    # Site combinations are consumed only by the Numba backend, and
    # prep_combinations returns a numba.typed.List — build it lazily so the
    # JAX path never imports numba.
    combos = None
    if backend == 'numba' and args.combinations is not None:
        from pylamap.utils import prep_combinations
        combos = prep_combinations(args.combinations)

    def run_surface(df, raster_path, output_path, save_surface=True):
        """Call the right backend and return (surface, output_profile)."""
        # The loader scaled the site samples; the backend scales the cells alike.
        applied = getattr(dataset, 'applied_feature_scales', None) or {}
        feature_scales = {b: f for b, f in applied.items() if f != 1.0} or None
        if backend == 'jax':
            from pylamap.lamap_jax import par_lamap_jax
            return par_lamap_jax(
                df=df,
                raster_path=raster_path,
                output_path=output_path,
                maxsites=maxsites,
                weightfun=args.weight_fun,
                weightparams=np.array([args.weight_params]),
                interpolate=args.interpolate,
                nosupport=0.0,
                steps_method=args.steps_method,
                steps=args.steps,
                normalization=args.normalization,
                save_surface=save_surface,
                feature_scales=feature_scales,
                score=args.score,
            )
        else:
            from pylamap.parlamap import par_lamap_numba
            return par_lamap_numba(
                df=df,
                raster_path=raster_path,
                output_path=output_path,
                maxsites=maxsites,
                combinations=combos,
                weightfun=args.weight_fun,
                weightparams=np.array([args.weight_params]),
                interpolate=args.interpolate,
                benchmark=False,
                seed=args.seed,
                num_combinations=args.combinations,
                num_workers=args.num_workers,
                period=args.period,
                pca=dataset.pca if dataset is not None else None,
                dataset=args.dataset,
                save_surface=save_surface,
                nosupport=0.0,
                steps_method=args.steps_method,
                steps=args.steps,
                normalization=args.normalization,
                log_space=args.log_space,
                feature_scales=feature_scales,
            )

    if args.kfold:
        if dataset is not None:
            knownsitedf = dataset.get_all_kfold_data('stratified_kfold')
        else:
            raise ValueError("K-fold not supported with CSV input (use dataset loader instead)")
        raster_path = (
            os.path.join(args.raster_path, f"{args.period}_multiband.tif")
            if args.dataset == 'DEM'
            else os.path.join(args.raster_path, f"landsat_{args.period}_multiband.tif")
        )
        with rasterio.open(raster_path) as src:
            raster_height, raster_width = src.height, src.width
        lamap_surface = np.zeros((5, raster_height, raster_width))
        all_fold_metrics = []
        for fold in range(5):
            print('Processing fold', fold, flush=True)
            fold_df_train = knownsitedf[fold]['train']
            fold_df_val = knownsitedf[fold]['val']

            fold_surface, output_profile = run_surface(fold_df_train, raster_path, output_path)
            px, py = fold_df_val['px'].values.astype(np.int32), fold_df_val['py'].values.astype(np.int32)
            val_predictions = fold_surface[py, px].flatten()
            val_targets = np.ones_like(val_predictions)  # All validation sites are positive
            fold_metrics = compute_metrics(predictions=val_predictions, targets=val_targets, mode=f'val')
            fold_metrics['fold'] = fold
            all_fold_metrics.append(fold_metrics)
            
            lamap_surface[fold] = fold_surface

        lamap_surface = np.nanmean(lamap_surface, axis=0)

        # Write output raster
        output_profile.update(
            dtype=rasterio.float32,
            count=1,
            compress='lzw'
        )
        
        with rasterio.open(output_path, 'w', **output_profile) as dst:
            dst.write(lamap_surface.astype(rasterio.float32), 1)
            
        # Convert metrics to DataFrame and save
        metrics_df = pd.DataFrame(all_fold_metrics)

        # Compute summary statistics across folds
        summary_metrics = {}
        numeric_columns = [col for col in metrics_df.columns if col not in ['fold'] and pd.api.types.is_numeric_dtype(metrics_df[col])]

        for col in numeric_columns:
            summary_metrics[f'{col}_mean'] = metrics_df[col].mean()
            summary_metrics[f'{col}_std'] = metrics_df[col].std()
            summary_metrics[f'{col}_min'] = metrics_df[col].min()
            summary_metrics[f'{col}_max'] = metrics_df[col].max()

        # Add summary row
        summary_row = summary_metrics.copy()
        summary_row['fold'] = 'summary'
        summary_df = pd.DataFrame([summary_row])

        # Combine fold metrics with summary
        final_metrics_df = pd.concat([metrics_df, summary_df], ignore_index=True)

        # Save to CSV
        metrics_csv_path = output_path.replace('.tif', '_metrics.csv')
        final_metrics_df.to_csv(metrics_csv_path, index=False)

        print(f"Metrics saved to: {metrics_csv_path}")
        print(f"Final metrics summary:")
        for key, value in summary_metrics.items():
            if 'mean' in key:
                print(f"  {key}: {value:.4f}")
            
    else:
        if dataset is not None:
            knownsitedf = dataset.load_data('full')
        # else: knownsitedf already loaded from CSV

        raster_path = (
            os.path.join(args.raster_path, f"{args.period}_multiband.tif")
            if args.dataset == 'DEM'
            else os.path.join(args.raster_path, f"landsat_{args.period}_multiband.tif")
        )
        fold_surface, _ = run_surface(knownsitedf, raster_path, output_path)
        
        px, py = knownsitedf['px'].values.astype(np.int32), knownsitedf['py'].values.astype(np.int32)
        predictions = fold_surface[py,px].flatten()
        targets = np.ones_like(fold_surface)  
        targets = targets[py, px].flatten()
        metrics = compute_metrics(predictions=predictions, targets=targets, mode=f'val')
        metrics_df = pd.DataFrame(metrics, index=[0])
        
        # Compute summary statistics across folds
        summary_metrics = {}
        numeric_columns = [col for col in metrics_df.columns if col not in ['fold'] and pd.api.types.is_numeric_dtype(metrics_df[col])]

        for col in numeric_columns:
            summary_metrics[f'{col}_mean'] = metrics_df[col].mean()
            summary_metrics[f'{col}_std'] = metrics_df[col].std()
            summary_metrics[f'{col}_min'] = metrics_df[col].min()
            summary_metrics[f'{col}_max'] = metrics_df[col].max()

        # Add summary row
        summary_row = summary_metrics.copy()
        summary_row['fold'] = 'summary'
        summary_df = pd.DataFrame([summary_row])

        # Combine fold metrics with summary
        final_metrics_df = pd.concat([metrics_df, summary_df], ignore_index=True)

        # Save to CSV
        metrics_csv_path = output_path.replace('.tif', '_metrics.csv')
        final_metrics_df.to_csv(metrics_csv_path, index=False)

        print(f"Metrics saved to: {metrics_csv_path}")
        print(f"Final metrics summary:")
        for key, value in summary_metrics.items():
            if 'mean' in key:
                print(f"  {key}: {value:.4f}")
    
if __name__ == "__main__":
    main()
    