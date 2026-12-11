from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
from rescue_common import *


BANDS = ("LST_Day_1km", "QC_Day", "LST_Night_1km", "QC_Night")


def aggregate(lst, qc, spec, flat, groups, weights, n_grid):
    values = lst.ravel()[flat]
    quality = qc.ravel()[flat]
    valid = qc_mask(values, quality, spec)
    valid_weights = np.where(valid, weights, 0.0)
    denominator = np.bincount(groups, weights=valid_weights, minlength=n_grid)
    numerator = np.bincount(groups, weights=np.where(valid, values*weights, 0.0), minlength=n_grid)
    count = np.bincount(groups[valid], minlength=n_grid)
    output = np.full(n_grid, np.nan, dtype=np.float32)
    keep = denominator > 0
    output[keep] = (numerator[keep]/denominator[keep]*0.02-273.15).astype(np.float32)
    return output, count.astype(np.uint8)


def qa_date_rows(year, date, source_file, arrays, unique_flat, aggregated):
    rows = []
    masks = {}
    for state in ["day", "night"]:
        lst = arrays[f"LST_{state.title()}_1km"].ravel()[unique_flat]
        qc = arrays[f"QC_{state.title()}"] .ravel()[unique_flat]
        decoded = decode_qc(qc)
        produced = qc_mask(lst, qc, "Q0")
        masks[state] = {spec: qc_mask(lst, qc, spec) for spec in SPECS}
        row = {"year": year, "date": date, "source_file": source_file, "day_night": state,
               "native_pixel_observations": len(lst), "produced_lst": int(produced.sum())}
        for value in range(4):
            row[f"mandatory_{value:02b}"] = int((decoded["mandatory"] == value).sum())
        row["produced_lst_error_le_1K"] = int((produced & (decoded["lst_error"] == 0)).sum())
        row["produced_lst_error_le_2K"] = int((produced & (decoded["lst_error"] <= 1)).sum())
        row["produced_emissivity_error_le_002"] = int((produced & (decoded["emissivity_error"] <= 1)).sum())
        for spec in SPECS:
            row[f"{spec}_retained_native_pixels"] = int(masks[state][spec].sum())
            row[f"{spec}_retained_project_grids"] = int(np.isfinite(aggregated[f"{spec}_{state}"]).sum())
        rows.append(row)
    joint = {"year": year, "date": date, "source_file": source_file}
    for spec in SPECS:
        joint[f"{spec}_same_native_pixel_pairs"] = int((masks["day"][spec] & masks["night"][spec]).sum())
        joint[f"{spec}_same_project_grid_pairs"] = int((np.isfinite(aggregated[f"{spec}_day"]) & np.isfinite(aggregated[f"{spec}_night"])).sum())
    return rows, joint


def process_year(year, mapping, meta, lookup):
    final = DAILY_ROOT / f"area_weighted_native_daily_{year}.parquet"
    qa_final = RESULT_ROOT / f"02_QA_date_distribution_{year}.parquet"
    joint_final = RESULT_ROOT / f"02_joint_availability_{year}.parquet"
    if final.exists() and qa_final.exists() and joint_final.exists():
        print(f"reuse {year}", flush=True)
        return
    files = sorted(path for path in RAW_HDF.glob(f"MOD11A1.A{year}*.hdf")
                   if pd.Timestamp(year=year,month=4,day=16).date() <= parse_date(path) <= pd.Timestamp(year=year,month=10,day=15).date())
    r0,r1 = meta["subset_rows"]
    c0,c1 = meta["subset_cols"]
    width = c1-c0+1
    flat = ((mapping.native_row.to_numpy()-r0)*width + (mapping.native_col.to_numpy()-c0)).astype(np.int64)
    unique_flat = np.unique(flat)
    groups = mapping.grid_index.to_numpy(dtype=np.int32)
    weights = mapping.grid_weight.to_numpy(dtype=np.float64)
    n_grid = len(lookup)
    temp = final.with_suffix(".tmp.parquet")
    writer = None
    buffer = []
    qa_rows, joint_rows = [], []
    rows_written = 0
    started = time.time()
    try:
        for sequence, path in enumerate(files, 1):
            hdf = open_hdf(path)
            arrays = {band:hdf.select(band).get(start=(r0,c0),count=(r1-r0+1,c1-c0+1)) for band in BANDS}
            hdf.end()
            values = {}
            for spec in SPECS:
                for state in ["day", "night"]:
                    values[f"{spec}_{state}"], values[f"{spec}_{state}_native_n"] = aggregate(
                        arrays[f"LST_{state.title()}_1km"], arrays[f"QC_{state.title()}"], spec,
                        flat, groups, weights, n_grid,
                    )
            broad = np.isfinite(values["Q0_day"]) | np.isfinite(values["Q0_night"])
            indices = np.flatnonzero(broad)
            date = parse_date(path)
            frame = pd.DataFrame({
                "grid_index": indices.astype(np.int32), "date": pd.to_datetime(str(date)),
                "year": np.full(len(indices), year, dtype=np.int16),
                "day_of_year": np.full(len(indices), date.timetuple().tm_yday, dtype=np.int16),
                **{name:array[indices] for name,array in values.items()},
            })
            buffer.append(frame)
            qa, joint = qa_date_rows(year, date, path.name, arrays, unique_flat, values)
            qa_rows.extend(qa); joint_rows.append(joint)
            if len(buffer) >= 10 or sequence == len(files):
                batch = pd.concat(buffer, ignore_index=True)
                table = pa.Table.from_pandas(batch, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema, compression="zstd", compression_level=6)
                writer.write_table(table, row_group_size=250000)
                rows_written += len(batch); buffer=[]
            if sequence % 25 == 0 or sequence == len(files):
                print(f"{year}: {sequence}/{len(files)} rows={rows_written:,} elapsed={time.time()-started:.1f}s", flush=True)
    finally:
        if writer is not None:
            writer.close()
    temp.replace(final)
    pd.DataFrame(qa_rows).to_parquet(qa_final, index=False)
    pd.DataFrame(joint_rows).to_parquet(joint_final, index=False)


def finalize():
    qa = pd.concat([pd.read_parquet(path) for path in sorted(RESULT_ROOT.glob("02_QA_date_distribution_*.parquet"))], ignore_index=True)
    joint = pd.concat([pd.read_parquet(path) for path in sorted(RESULT_ROOT.glob("02_joint_availability_*.parquet"))], ignore_index=True)
    qa.to_parquet(RESULT_ROOT / "02_QA_date_distribution_all.parquet", index=False)
    joint.to_parquet(RESULT_ROOT / "02_joint_availability_all.parquet", index=False)
    sum_cols = [column for column in qa.columns if column not in ["year","date","source_file","day_night"]]
    annual = qa.groupby(["year","day_night"], as_index=False)[sum_cols].sum()
    for value in range(4):
        annual[f"mandatory_{value:02b}_proportion"] = annual[f"mandatory_{value:02b}"] / annual.native_pixel_observations
    annual["produced_lst_error_le_1K_proportion"] = annual.produced_lst_error_le_1K / annual.produced_lst.replace(0,np.nan)
    annual["produced_lst_error_le_2K_proportion"] = annual.produced_lst_error_le_2K / annual.produced_lst.replace(0,np.nan)
    annual["produced_emissivity_error_le_002_proportion"] = annual.produced_emissivity_error_le_002 / annual.produced_lst.replace(0,np.nan)
    annual.to_parquet(RESULT_ROOT / "02_QA_annual_distribution.parquet", index=False)

    lookup = grid_lookup()
    daily_glob = str((DAILY_ROOT / "area_weighted_native_daily_*.parquet").as_posix())
    import duckdb
    con = duckdb.connect()
    sample = con.execute(f"""
      WITH candidates AS (
        SELECT d.*, l.grid_id, l.city_code,
          row_number() OVER (PARTITION BY l.city_code ORDER BY hash(d.grid_index,d.date,{SEED})) AS sample_rank
        FROM read_parquet('{daily_glob}') d JOIN read_parquet('{(PRIOR_QC_ROOT/'grid_lookup.parquet').as_posix()}') l USING(grid_index)
        WHERE d.Q0_day IS NOT NULL OR d.Q0_night IS NOT NULL
      )
      SELECT * EXCLUDE(sample_rank) FROM candidates WHERE sample_rank <= 10
    """).df()
    allocations = {city:(10 if i==0 else 9) for i,city in enumerate(sorted(sample.city_code.unique()))}
    parts=[]
    for i,(city,n) in enumerate(allocations.items()):
        group=sample[sample.city_code==city]
        parts.append(group.sample(n=n,random_state=SEED+i))
    spot=pd.concat(parts,ignore_index=True)
    file_map={pd.Timestamp(parse_date(path)):path.name for path in RAW_HDF.glob("*.hdf")}
    spot["source_file"]=spot.date.map(file_map)
    for spec in SPECS:
        spot[f"{spec}_day_valid"]=spot[f"{spec}_day"].notna()
        spot[f"{spec}_night_valid"]=spot[f"{spec}_night"].notna()
        spot[f"{spec}_grid_pair_valid"]=spot[f"{spec}_day_valid"] & spot[f"{spec}_night_valid"]
    keep=["date","source_file","grid_id","grid_index","city_code"]+[f"{spec}_{suffix}" for spec in SPECS for suffix in ["day","night","day_native_n","night_native_n","day_valid","night_valid","grid_pair_valid"]]
    spot[keep].sort_values(["city_code","date","grid_id"]).to_csv(RESULT_ROOT/"02_date_grid_pairing_spotcheck_100.csv",index=False)
    manifest=[]
    for path in sorted(DAILY_ROOT.glob("*.parquet")):
        metadata=pq.ParquetFile(path).metadata
        manifest.append({"file":path.name,"rows":metadata.num_rows,"row_groups":metadata.num_row_groups,"bytes":path.stat().st_size})
    pd.DataFrame(manifest).to_parquet(RESULT_ROOT/"02_native_daily_manifest.parquet",index=False)
    print(pd.DataFrame(manifest).to_string(index=False))
    print(annual[["year","day_night","mandatory_00_proportion","mandatory_01_proportion","mandatory_10_proportion","mandatory_11_proportion"]].to_string(index=False))


def main():
    ensure_dirs()
    mapping = pd.read_parquet(RESULT_ROOT / "01_area_overlap_mapping.parquet")
    _, meta = mapping_and_meta()
    lookup = grid_lookup()
    for year in range(2003,2025):
        process_year(year,mapping,meta,lookup)
    finalize()


if __name__ == "__main__":
    main()
