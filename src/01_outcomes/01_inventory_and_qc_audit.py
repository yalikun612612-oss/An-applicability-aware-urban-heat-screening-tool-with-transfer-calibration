from __future__ import annotations

import datetime as dt
import json
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyhdf.SD import SD, SDC

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
from final_qc_common import *

def main():
    ensure_dirs()
    out=RESULT_ROOT/"01_native_qc_audit"; out.mkdir(parents=True,exist_ok=True)
    files=sorted(RAW_ROOT.glob("*.hdf"))
    dates=[parse_hdf_date(p) for p in files]
    expected=[dt.date(y,4,16)+dt.timedelta(days=i) for y in range(2003,2025) for i in range((dt.date(y,10,15)-dt.date(y,4,16)).days+1)]
    missing=sorted(set(expected)-set(dates))
    if [str(x) for x in missing] != MISSING_PRODUCT_DATES:
        raise RuntimeError(f"Unexpected missing dates: {missing}")
    manifest=pd.DataFrame({"source_file":[p.name for p in files],"date":dates,"tile":[parse_tile(p) for p in files],"collection":"061","bytes":[p.stat().st_size for p in files]})
    manifest.to_parquet(out/"acquisition_manifest.parquet",index=False)
    available=set(dates)
    pd.DataFrame({"date":expected,"available":[d in available for d in expected],"status":["available" if d in available else "Terra platform-level no science-data production" for d in expected],"absence_cause":[pd.NA if d in available else "hardware anomaly or major orbital maneuver" for d in expected],"processing_failure":[False for _ in expected]}).to_parquet(out/"exact_date_list.parquet",index=False)
    sample=files[len(files)//2]
    h=open_hdf(sample)
    bands={}
    for name in ["LST_Day_1km","QC_Day","LST_Night_1km","QC_Night"]:
        s=h.select(name)
        bands[name]={"dimensions":list(s.info()[2]),"type_code":s.info()[3],"attributes":s.attributes()}
    write_json(out/"product_collection_metadata.json",{"product":"MOD11A1","collection":"6.1","tile":"h28v06","sample":sample.name,"bands":bands,"official_user_guide":"MOD11_User_Guide_V61.pdf, LP DAAC document 715","official_url":"https://lpdaac.usgs.gov/documents/715/MOD11_User_Guide_V61.pdf"})
    mapping,meta=build_pixel_mapping()
    rng=np.random.default_rng(RANDOM_SEED)
    chosen=np.linspace(0,len(files)-1,50,dtype=int)
    rows=[]
    r0,r1=meta["subset_rows"]; c0,c1=meta["subset_cols"]
    maprows=mapping[["native_row","native_col","grid_id","city_code"]].drop_duplicates(["native_row","native_col"])
    for fi in chosen:
        p=files[fi]; h=open_hdf(p)
        pick=maprows.iloc[rng.choice(len(maprows),size=min(20,len(maprows)),replace=False)].copy()
        for state,lstband,qband in [("Day","LST_Day_1km","QC_Day"),("Night","LST_Night_1km","QC_Night")]:
            lst=h.select(lstband).get(start=(r0,c0),count=(r1-r0+1,c1-c0+1))
            qc=h.select(qband).get(start=(r0,c0),count=(r1-r0+1,c1-c0+1))
            for rec in pick.itertuples(index=False):
                raw=int(qc[int(rec.native_row)-r0,int(rec.native_col)-c0])
                dn=int(lst[int(rec.native_row)-r0,int(rec.native_col)-c0])
                d=decode_qc(np.array([raw],dtype=np.uint8))
                rows.append({"raw_qc_byte":raw,"mandatory_qa":int(d["mandatory_qa"][0]),"data_quality":int(d["data_quality"][0]),"emissivity_error":int(d["emissivity_error"][0]),"lst_error":int(d["lst_error"][0]),"day_night":state,"date":parse_hdf_date(p),"tile":"h28v06","native_row":int(rec.native_row),"native_col":int(rec.native_col),"grid_id":rec.grid_id,"city_code":rec.city_code,"lst_dn":dn,"source_file":p.name})
    spot=pd.DataFrame(rows)
    spot=spot.sort_values(["raw_qc_byte","date","day_night"]).drop_duplicates(["raw_qc_byte","date","day_night","native_row","native_col"])
    # Preserve broad byte/date coverage while returning a deterministic 100-row audit.
    base=spot.groupby(["day_night","raw_qc_byte"],group_keys=False).head(4)
    remaining=spot.drop(index=base.index)
    needed=max(0,100-len(base))
    audit=pd.concat([base,remaining.sample(n=min(needed,len(remaining)),random_state=RANDOM_SEED)],ignore_index=True).head(100)
    audit["mandatory_qa_label"]=audit.mandatory_qa.map({0:"good quality",1:"other quality",2:"not produced due to cloud",3:"not produced for other reasons"})
    audit["data_quality_label"]=audit.data_quality.map({0:"good quality",1:"other quality",2:"TBD",3:"TBD"})
    audit["emissivity_error_label"]=audit.emissivity_error.map({0:"<=0.01",1:"<=0.02",2:"<=0.04",3:">0.04"})
    audit["lst_error_label"]=audit.lst_error.map({0:"<=1 K",1:"<=2 K",2:"<=3 K",3:">3 K"})
    audit.sort_values(["date","day_night","raw_qc_byte"]).to_csv(out/"QA_bit_decode_spotcheck.csv",index=False)
    test=subprocess.run([sys.executable,str(CODE_ROOT/"test_qc_decode.py")],capture_output=True,text=True)
    (out/"unit_test_log.txt").write_text(test.stdout+test.stderr,encoding="utf-8")
    if test.returncode:
        raise RuntimeError("QA bit unit tests failed")
    env={"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__,"pyhdf":__import__("pyhdf").__version__ if hasattr(__import__("pyhdf"),"__version__") else "installed","random_seed":RANDOM_SEED}
    write_json(out/"software_environment.json",env)
    readme=f"""# Native MOD11A1 QC audit

- Product: MODIS Terra MOD11A1 Collection 6.1.
- Native tile: h28v06; 1,200 x 1,200 Sinusoidal grid.
- Requested dates: 16 April through 15 October, 2003-2024.
- Available HDF granules: {len(files):,} of {len(expected):,}.
- Terra platform-level no-science-product dates: {", ".join(MISSING_PRODUCT_DATES)}.
- Cause classification: Terra hardware anomaly or major orbital maneuver; these are not code omissions, download failures, or network interruptions.
- Bands: LST_Day_1km, QC_Day, LST_Night_1km, QC_Night.
- QC is decoded before aggregation. Aggregated modal QA from the historical export is not used.
- C2: mandatory QA = 00.
- C3: mandatory QA = 00, data quality = 00, emissivity error <=0.02, LST error <=1 K.
- C4: mandatory QA = 00 or 01, data quality = 00 or 01, emissivity error <=0.02, LST error <=2 K.
- Official definition: LP DAAC MOD11 Collection 6.1 User Guide, document 715.
- Unit tests: PASS.
"""
    (out/"README.md").write_text(readme,encoding="utf-8")
    print(json.dumps({"files":len(files),"expected":len(expected),"missing":MISSING_PRODUCT_DATES,"mapping":meta,"spotcheck_rows":len(pd.read_csv(out/"QA_bit_decode_spotcheck.csv"))},indent=2))

if __name__=="__main__":
    main()
