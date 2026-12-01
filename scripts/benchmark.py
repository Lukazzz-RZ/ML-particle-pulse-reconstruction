"""Fixed-seed synthetic comparison of a nominal-response NNLS baseline and the saved model."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np
from scipy.optimize import nnls
import tensorflow as tf
from src.sampler import (MAX_DELTAS,SIGNAL_LENGTH,Clip,mse_sin_padding,
                         H_variable,Generar_Datos_Etiquetados,
                         refinar_tiempos_y_amplitudes,agrupar_pred)

def waveform(params,t):
    return sum(a*H_variable(t-t0,p,q,c) for t0,a,c,p,q in params)

def nominal_fit(signal,t,center,total):
    # The neural model receives the true synthetic center and total
    # amplitude. Give the nominal-response baseline the same information.
    bins=np.arange(int(center)-5,int(center)+6)
    design=np.column_stack([H_variable(t-k,3.,3.,1.) for k in bins])
    a,_=nnls(design,signal,maxiter=2000)
    if a.sum()>0:
        a*=total/a.sum()
    return np.column_stack((bins,a,np.ones(len(bins)),np.full(len(bins),3.),np.full(len(bins),3.)))

def estimate_conditioning(signal, t):
    """Estimate time and amplitude using only the observed waveform.

    Single nominal impulse matched filter, not an oracle. The center is
    clipped to the training domain; amplitude is the nonnegative LS scale.
    """
    from src.sampler import T_MIN, T_MAX
    bins = np.arange(T_MIN, T_MAX + 1)
    design = np.column_stack([H_variable(t-k, 3., 3., 1.) for k in bins])
    norm = np.sum(design**2, axis=0)
    scale = np.maximum(0., design.T @ signal / norm)
    index = np.argmax(scale**2 * norm)
    return float(bins[index]), float(max(scale[index], 1e-6))


def scores(truth,pred):
    a={int(t):float(v) for t,v in truth}
    b={int(t):float(v) for t,v in agrupar_pred(pred,A_min=1.)}
    common=a.keys()&b.keys()
    return {"true_pulses":len(a),"predicted_pulses":len(b),"exact_bin_matches":len(common),
            "matched_amplitude_abs_error":sum(abs(a[t]-b[t]) for t in common),
            "total_amplitude_abs_error":abs(sum(a.values())-sum(b.values()))}

def paired_bootstrap(rows, seed, replicates=2000):
    """Paired waveform resampling, conditional on this synthetic generator."""
    baseline=np.array([r["relative_l2_clean"] for r in rows if r["method"]=="nominal_nnls"])
    rng=np.random.default_rng(seed)
    result={}
    for method in ("network","network_refined"):
        values=np.array([r["relative_l2_clean"] for r in rows if r["method"]==method])
        delta=values-baseline
        indices=rng.integers(0,len(delta),size=(replicates,len(delta)))
        means=delta[indices].mean(axis=1)
        result[method]={"mean_error_difference_vs_nnls":float(delta.mean()),
                        "percentile_95_interval":np.quantile(means,[.025,.975]).tolist()}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples",type=int,default=32)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--noise",type=float,default=0.03,help="Gaussian noise std / clean waveform peak")
    p.add_argument("--conditioning", choices=("oracle", "estimated"), default="oracle")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.samples<1 or args.noise<0:
        p.error("samples must be positive and noise nonnegative")
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    checkpoint=Path("models/best_model.keras")
    model=tf.keras.models.load_model(checkpoint,custom_objects={"Clip":Clip,"mse_sin_padding":mse_sin_padding},compile=False)
    sig,centers,labels,coef,total=Generar_Datos_Etiquetados(args.samples,max_d=MAX_DELTAS)
    rng=np.random.default_rng(args.seed)
    noisy=(sig+args.noise*np.max(np.abs(sig),axis=1,keepdims=True)*rng.normal(size=sig.shape)).astype(np.float32)
    t=np.arange(SIGNAL_LENGTH,dtype=float)
    # Estimate both conditioning inputs once from each noisy waveform.
    # Shared preprocessing time is reported separately for both methods.
    condition_times = []
    used_centers, used_total = centers.copy(), total.copy()
    for i in range(args.samples):
        start = perf_counter()
        if args.conditioning == "estimated":
            used_centers[i], used_total[i] = estimate_conditioning(noisy[i], t)
        condition_times.append(perf_counter()-start)
    # Warm up model inference outside timed comparisons.
    model([noisy[:1,:,None],used_centers[:1,None],used_total[:1,None]],training=False)
    rows=[]
    for i in range(args.samples):
        truth=labels[i].reshape(-1,2)
        truth=truth[truth[:,1]>0]
        start=perf_counter()
        nominal=nominal_fit(noisy[i],t,used_centers[i],used_total[i])
        baseline_time=perf_counter()-start
        start=perf_counter()
        pred=np.asarray(model([noisy[i:i+1,:,None],used_centers[i:i+1,None],used_total[i:i+1,None]],training=False))[0]
        network_time=perf_counter()-start
        if pred.shape!=(MAX_DELTAS,5) or not np.isfinite(pred).all():
            raise ValueError("Invalid network output")
        start=perf_counter()
        refined=refinar_tiempos_y_amplitudes(pred.reshape(-1).copy(),t,noisy[i],MAX_DELTAS,n_iter=1).reshape(MAX_DELTAS,5)
        refine_time=perf_counter()-start
        for method,params,elapsed in (("nominal_nnls",nominal,baseline_time),("network",pred,network_time),("network_refined",refined,network_time+refine_time)):
            wave=waveform(params,t)
            if not np.isfinite(wave).all():
                raise ValueError(f"{method}: nonfinite reconstructed waveform")
            rows.append({"sample":i,"method":method,**scores(truth,params),
                         "relative_l2_clean":float(np.linalg.norm(wave-sig[i])/np.linalg.norm(sig[i])),
                         "relative_l2_observed":float(np.linalg.norm(wave-noisy[i])/np.linalg.norm(noisy[i])),
                         "seconds":elapsed, "conditioning_seconds":condition_times[i]})
    summary={}
    for method in ("nominal_nnls","network","network_refined"):
        r=[x for x in rows if x["method"]==method]
        n=sum(x["exact_bin_matches"] for x in r)
        pred_count=sum(x["predicted_pulses"] for x in r)
        true_count=sum(x["true_pulses"] for x in r)
        summary[method]={"exact_bin_precision":n/pred_count if pred_count else None,
                         "exact_bin_recall":n/true_count,
                         "matched_amplitude_mae":sum(x["matched_amplitude_abs_error"] for x in r)/n if n else None,
                         "mean_total_amplitude_abs_error":float(np.mean([x["total_amplitude_abs_error"] for x in r])),
                         "mean_relative_l2_clean":float(np.mean([x["relative_l2_clean"] for x in r])),
                         "mean_seconds":float(np.mean([x["seconds"] for x in r]))}
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"per_waveform.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report={"seed":args.seed,"samples":args.samples,"noise_peak_fraction":args.noise,
            "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "tensorflow":tf.__version__,"numpy":np.__version__,
            "conditioning":args.conditioning,
            "conditioning_center_mae":float(np.mean(np.abs(used_centers-centers))),
            "conditioning_total_amplitude_mae":float(np.mean(np.abs(used_total-total))),
            "mean_conditioning_seconds":float(np.mean(condition_times)),
            "evaluation_scope":("Synthetic generator; "+args.conditioning+" center and amplitude shared by both methods. Exact-bin matching; pulses below amplitude 1 excluded from detection metrics. Not independent detector validation."),
            "methods":summary,"paired_bootstrap":paired_bootstrap(rows,args.seed)}
    (args.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
