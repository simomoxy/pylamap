"""
Data Loading Module
===================

Functions for loading site data from various formats (CSV, Excel) for both Cyprus and Sagalassos.
"""

import os
import pandas as pd
from pyproj import CRS, Transformer


def load_cyprus_settlements(csv_path, period_mapping=None):
    """
    Load Cyprus settlements from CSV and consolidate periods.

    Args:
        csv_path: Path to Cyprus_Settlements.csv
        period_mapping: Dict mapping consolidated periods to fine-grained periods

    Returns:
        DataFrame with columns: ID, Longitude, Latitude, consolidated_period
    """
    df = pd.read_csv(csv_path)
    logger = pd.logging.getLogger if hasattr(pd, 'logging') else print

    print(f"Loaded {len(df)} settlement records")
    print(f"Unique sites (ID): {df['ID'].nunique()}")
    print(f"Unique periods: {df['Period'].nunique()}")

    if period_mapping is None:
        # Default Cyprus period mapping
        period_mapping = {
            # EPI (Late Epipalaeolithic, 11000-9000 BCE) is its own period; it
            # used to sit in bronze_age. See preprocess_cyprus.PERIOD_MAPPING.
            'epipalaeolithic': ['EPI'],
            'neolithic': ['IAN', 'AEN_1', 'AEN_2', 'AEN_3', 'LAN', 'CN'],
            'chalcolithic': ['Ech', 'MCh', 'LCh'],
            'bronze_age': ['EC I', 'EC_I', 'EC II', 'EC_II', 'EC III', 'EC_III',
                           'MC I', 'MC_I', 'MC II', 'MC_II', 'MC III', 'MC_III',
                           'LC_I', 'LC_IIA', 'LC_IIB', 'LC_IIC', 'LC_IIIA', 'LC_IIIB'],
            'iron_age': ['CG_I', 'CG_II', 'CG_III', 'CA_I', 'CA_II', 'CC_I', 'CC_II'],
            'hellenistic': ['Hel_I', 'Hel_II'],
            'roman': ['E_Rom_I', 'E_Rom_II', 'L_Rom'],
            'byzantine': ['Byz_I', 'Byz_II'],
            'medieval_modern': ['eMed', 'Frank', 'Ven', 'Ott', 'Mod']
        }

    # Map fine-grained periods to consolidated periods
    def map_to_consolidated_period(period):
        for consolidated, fine_periods in period_mapping.items():
            if period in fine_periods:
                return consolidated
        return None

    df['consolidated_period'] = df['Period'].apply(map_to_consolidated_period)
    df = df[df['consolidated_period'].notna()]

    print(f"After consolidation: {len(df)} records in {df['consolidated_period'].nunique()} periods")
    print(df['consolidated_period'].value_counts())

    return df


def load_sagalassos_settlements(excel_path, period_mapping=None):
    """
    Load Sagalassos settlements from Excel and consolidate periods.

    Args:
        excel_path: Path to Saga_site_database.xlsx
        period_mapping: Dict mapping consolidated periods to Excel column names

    Returns:
        DataFrame with columns: ID, Longitude, Latitude, consolidated_period
    """
    df = pd.read_excel(excel_path)

    print(f"Loaded {len(df)} records from Excel")
    print(f"Unique sites (LOCATION CODE): {df['LOCATION CODE'].nunique()}")

    # Extract coordinates
    df['Longitude'] = pd.to_numeric(df['LOCATION E'], errors='coerce')
    df['Latitude'] = pd.to_numeric(df['LOCATION N'], errors='coerce')
    df = df[df['Longitude'].notna() & df['Latitude'].notna()]

    print(f"Sites with valid coordinates: {len(df)}")

    if period_mapping is None:
        # Default Sagalassos period mapping (Excel column names -> consolidated periods)
        period_mapping = {
            'late_prehistory': ['NEO', 'CHALCO', 'EBA', 'MBA', 'LBA'],
            'iron_age_archaic': ['EIA', 'ARCHAIC'],
            'achaemenid_hellenistic': ['ACHAEMENID', 'HELLENISTIC'],
            'roman_imperial': ['ROM IMPERIAL'],
            'late_antique': ['L ANTIQUE'],
            'byzantine': ['BYZANTINE'],
            'ottoman': ['OTTOMAN']
        }

    # Convert Excel columns to period assignments
    # Each site can belong to multiple periods
    site_records = []

    for _, row in df.iterrows():
        site_id = row['LOCATION CODE']
        lon = row['Longitude']
        lat = row['Latitude']

        for consolidated_period, excel_cols in period_mapping.items():
            # Check if site has any activity in this period's columns
            for col in excel_cols:
                if col in df.columns and pd.notna(row[col]) and row[col] == 1.0:
                    site_records.append({
                        'ID': site_id,
                        'Longitude': lon,
                        'Latitude': lat,
                        'consolidated_period': consolidated_period
                    })
                    break  # Only add once per consolidated period

    result_df = pd.DataFrame(site_records)
    print(f"After period consolidation: {len(result_df)} site-period assignments")
    print(result_df['consolidated_period'].value_counts())

    return result_df


def create_coordinate_transformer(source_crs='EPSG:4326', target_crs='EPSG:32636'):
    """
    Create a PyProj coordinate transformer.

    Args:
        source_crs: Source CRS (default: WGS84)
        target_crs: Target CRS (default: UTM Zone 36N)

    Returns:
        Transformer object
    """
    source = CRS.from_string(source_crs)
    target = CRS.from_string(target_crs)
    return Transformer.from_crs(source, target, always_xy=True)
