import os
import pickle
import numpy as np
import pymc as pm
import arviz as az
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---- Constants ----
REALIZATION_DIR = "ssa_realizations"
OUTPUT_FILE = "inference_results_100pt.pkl"
NUM_REALIZATIONS = 100
k = 50
n = 3

# ---- Activation, Repression, Degradation ----
def f_act(x, cont_i):
    beta, k, n = cont_i
    return beta * (x ** n) / (k ** n + x ** n)

def f_rep(x, cont_i):
    gamma, k, n = cont_i
    return gamma * (k ** n) / (k ** n + x ** n)

def f_deg(x, cont_i):
    alpha = cont_i
    return alpha * x

def FG(x, cont):
    cont_a, cont_r, cont_d = cont
    f_a = f_act(x, cont_a)
    f_r = f_rep(x, cont_r)
    f_d = f_deg(x, cont_d)
    F = f_a + f_r - f_d
    G = f_a + f_r + f_d
    return F, G

# ---- Regularized Horseshoe Prior ----
def regularized_horseshoe(prefix, nu_l=1, sigma_l=1, nu_tau=1, sigma_tau=0.1, alpha_c=2.0, beta_c=2.0):
    l = pm.HalfStudentT(f'{prefix}_l', nu=nu_l, sigma=sigma_l)
    tau = pm.HalfStudentT(f'{prefix}_tau', nu=nu_tau, sigma=sigma_tau)
    c = pm.InverseGamma(f'{prefix}_c', alpha=alpha_c, beta=beta_c)
    lt = pm.Deterministic(f'{prefix}_lt', pm.math.sqrt(c) * l / pm.math.sqrt(c + pm.math.sqr(tau) * pm.math.sqr(l)))
    z = pm.Normal(f'{prefix}_z', mu=0, sigma=1)
    beta = pm.Deterministic(f'{prefix}', z * tau * lt)
    return beta

# ---- PyMC Inference Model ----
def build_cle_model(xt, dxt, dt, k, n):
    with pm.Model() as model:
        beta11 = regularized_horseshoe('beta11')
        gamma11 = regularized_horseshoe('gamma11')
        alpha = pm.HalfNormal("alpha", sigma=4)

        cont_a = [beta11, k, n]
        cont_r = [gamma11, k, n]
        cont_d = alpha

        F, G = FG(xt, [cont_a, cont_r, cont_d])

        mu = F * dt
        sig = pm.math.sqrt(pm.math.maximum(G, 1e-8)) * pm.math.sqrt(dt)

        pm.Normal("obs", mu=mu, sigma=sig, observed=dxt)

    return model



# ---- Worker function for parallel processing ----
def run_inference(i):
    file_path = os.path.join(REALIZATION_DIR, f"realization_100pt{i+1:03d}.pkl")
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)

        x = np.array(data['x'], dtype='float64')  # better precision
        t = np.array(data['time'], dtype='float64')

        xt = x[:-1]
        dxt = x[1:] - x[:-1]
        dt = t[1] - t[0]

        # Build model with this realization's data
        model = build_cle_model(xt, dxt, dt, k=50, n=3)

        # Optional: set seed per realization for reproducibility
        seed = 1000 + i
        with model:
            trace = pm.sample(
                draws=2000,           # ↓↓↓ MUCH more reasonable
                tune=1000,
                chains=4,
                target_accept=0.95,
                random_seed=seed,
                return_inferencedata=True
            )

        print(f"✅ Realization {i+1} done.")
        return (i, trace)

    except Exception as e:
        print(f"❌ Realization {i+1} failed: {e}")
        import traceback
        traceback.print_exc()
        return (i, None)
# ---- Main loop ----
def main():
    all_traces = [None] * NUM_REALIZATIONS
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(run_inference, i) for i in range(NUM_REALIZATIONS)]
        for future in as_completed(futures):
            i, trace = future.result()
            all_traces[i] = trace

            # Save after each result
            with open(OUTPUT_FILE, "wb") as f:
                pickle.dump(all_traces, f)

    print("🎉 All parallel inferences completed.")

if __name__ == "__main__":
    main()
