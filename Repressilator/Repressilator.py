# %%
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pickle
import timeit
#import aesara.tensor as at
from arviz.plots import plot_utils as azpu
import pandas as pd
import decimal
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf
import arviz as az
import matplotlib.gridspec as gridspec

from pymc import HalfCauchy, Model, Normal,sample, Uniform
print(f"Running on PyMC3 v{pm.__version__}")


RANDOM_SEED = 8927
rng = np.random.default_rng(RANDOM_SEED)

%config InlineBackend.figure_format = 'retina'
az.style.use("arviz-darkgrid")



with open('data_rep.pickle', 'rb') as f:
    
  t_ssa,X1_ssa, X2_ssa,X3_ssa  = pickle.load(f)

dt  =t_ssa[1]-t_ssa[0]
n_seq = len(t_ori)

t_ssa,X1_ssa, X2_ssa,X3_ssa 

def return_data(n_data,type_data,t_last):
    # This function is only for bring the data.
    x1_ssa = X1_ssa
    x2_ssa = X2_ssa
    x3_ssa =  X3_ssa
    if type_data == 'ssa':
        x1 = x1_ssa.copy()
        x2 = x2_ssa.copy()
        x3 = x3_ssa.copy()
    XX1 = x1[:-1]
    dXX1 = x1[1:]- x1[:-1]
    XX2 = x2[:-1]
    dXX2 = x2[1:]- x2[:-1]
    XX3 = x3[:-1]
    dXX3 = x3[1:]- x3[:-1]
    
    return XX1[:t_last], dXX1[:t_last], XX2[:t_last], dXX2[:t_last],XX3[:t_last], dXX3[:t_last]


Type_data = ['ssa']
n_type = 0

# decide length of trajectory 
t_last = 2999

# decide dt
DT= [1]
n_dt = 0 

# which trajectories will be used. 
n_data = 0

type_data = Type_data[n_type]
dt = DT[n_dt]
print(len(t_ori[:t_last]))
#print(len(XX1))
#print(dXX1)
#print(dXX2)
#print(dXX3)
print(dt)
XX1, dXX1, XX2, dXX2,XX3,dXX3 = return_data(n_data,type_data,t_last)

plt.plot(t_ori[:t_last],XX1,label = 'x1')
plt.plot(t_ori[:t_last], XX2, label = 'x2')
plt.plot(t_ori[:t_last], XX3, label = 'x3')
plt.title(type_data+' ,dt = %s' %dt)
plt.legend()


def regularized_horseshoe(prefix, nu_l=1, sigma_l=1, nu_tau=1, sigma_tau=0.1, alpha_c=0.5*4, beta_c=0.5*4):
    l = pm.HalfStudentT(f'{prefix}_l', nu=nu_l, sigma=sigma_l)
    tau = pm.HalfStudentT(f'{prefix}_tau', nu=nu_tau, sigma=sigma_tau)
    c = pm.InverseGamma(f'{prefix}_c', alpha=alpha_c, beta=beta_c)
    lt = pm.Deterministic(f'{prefix}_lt', pm.math.sqrt(c) * l / pm.math.sqrt(c + pm.math.sqr(tau) * pm.math.sqr(l)))
    z = pm.Normal(f'{prefix}_z', mu=0, sigma=1)
    beta = pm.Deterministic(f'{prefix}', z * tau * lt)
    return beta


def mcmc_model_cle(x1,x2,x3, dx1, dx2,dx3, dt):
    with pm.Model() as model:
        
        
        beta11 = regularized_horseshoe("beta11")
        beta12 = regularized_horseshoe('beta12')
        beta13 = regularized_horseshoe("beta13")
        beta22 = regularized_horseshoe("beta22")
        beta21 = regularized_horseshoe("beta21")
        beta23 = regularized_horseshoe("beta23")
        beta33 = regularized_horseshoe("beta33")
        beta31 = regularized_horseshoe("beta31")
        beta32 = regularized_horseshoe("beta32")


        gamma11 = regularized_horseshoe("gamma11")
        gamma12 = regularized_horseshoe("gamma12")
        gamma13 = regularized_horseshoe("gamma13")
        gamma22 = regularized_horseshoe("gamma22")
        gamma21 = regularized_horseshoe("gamma21")
        gamma23 = regularized_horseshoe("gamma23")
        gamma33 = regularized_horseshoe("gamma33")
        gamma31 = regularized_horseshoe("gamma31")
        gamma32 = regularized_horseshoe("gamma32")
        
        

        
        #Kr=pm.Gamma("Kr",alpha=320,beta=10)
        K3= 90
        K1=70
        K2=50
        n3 = 2
        n1=2
        n2=2
        a1 = pm.HalfNormal("a1", sigma=4)
        a2 = pm.HalfNormal("a2", sigma=4)
        a3 = pm.HalfNormal("a3", sigma=4)
       
   

        F1=dt*(beta11*(pow(x1,n1)/(pow(K1,n1)+pow(x1,n1)))+
               gamma11*(pow(K1,n1)/(pow(K1,n1)+pow(x1,n1)))+
               beta12*(pow(x2,n2)/(pow(K2,n2)+pow(x2,n2)))+
               gamma12*(pow(K2,n2)/(pow(K2,n2)+pow(x2,n2)))+
               beta13*(pow(x3,n3)/(pow(K3,n3)+pow(x3,n3)))+
               gamma13*(pow(K3,n3)/(pow(K3,n3)+pow(x3,n3)))-a1*x1)


        
        F2 = dt * (beta22*(pow(x2,n2)/(pow(K2,n2)+pow(x2,n2)))+
               gamma22*(pow(K2,n2)/(pow(K2,n2)+pow(x2,n2)))+
               beta21*(pow(x1,n1)/(pow(K1,n1)+pow(x1,n1)))+
               gamma21*(pow(K1,n1)/(pow(K1,n1)+pow(x1,n1)))+
               beta23*(pow(x3,n3)/(pow(K3,n3)+pow(x3,n3)))+
               gamma23*(pow(K3,n3)/(pow(K3,n3)+pow(x3,n3)))-a2*x2)

        
        F3 = dt *  (beta31*(pow(x1,n1)/(pow(K1,n1)+pow(x1,n1)))+
               gamma31*(pow(K1,n1)/(pow(K1,n1)+pow(x1,n1)))+
               beta32*(pow(x2,n2)/(pow(K2,n2)+pow(x2,n2)))+
               gamma32*(pow(K2,n2)/(pow(K2,n2)+pow(x2,n2)))+
               beta33*(pow(x3,n3)/(pow(K3,n3)+pow(x3,n3)))+
               gamma33*(pow(K3,n3)/(pow(K3,n3)+pow(x3,n3)))-a3*x3)

        
        
        
        
        G1 = pm.math.sqrt(dt)*(pm.math.sqrt(pm.math.abs(beta11*(pow(x1,n1)/(pow(K1,n1)+pow(x1,n1))))+
                                           pm.math.abs(gamma11*(pow(K1,n1)/(pow(K1,n1)+pow(x1,n1))))+
                                           pm.math.abs(beta12*(pow(x2,n2)/(pow(K2,n2)+pow(x2,n2))))+
                                           pm.math.abs(gamma12*(pow(K2,n2)/(pow(K2,n2)+pow(x2,n2))))+
                                           pm.math.abs( beta13*(pow(x3,n3)/(pow(K3,n3)+pow(x3,n3))))+
                                           pm.math.abs(  gamma13*(pow(K3,n3)/(pow(K3,n3)+pow(x3,n3))))+
                                           pm.math.abs(a1*x1)))
        
                               
                               
                               
        G2 = pm.math.sqrt(dt) * (
        pm.math.sqrt(pm.math.abs(beta22*(pow(x2,n2)/(pow(K2,n2)+pow(x2,n2))))+
                    pm.math.abs( gamma22*(pow(K2,n2)/(pow(K2,n2)+pow(x2,n2))))+
                    pm.math.abs(beta21*(pow(x1,n1)/(pow(K1,n1)+pow(x1,n1))))+
                    pm.math.abs(gamma21*(pow(K1,n1)/(pow(K1,n1)+pow(x1,n1))))+
                    pm.math.abs(beta23*(pow(x3,n3)/(pow(K3,n3)+pow(x3,n3))))+
                    pm.math.abs(beta23*(pow(x3,n3)/(pow(K3,n3)+pow(x3,n3))))+
                    pm.math.abs(a2*x2)))



            
        G3= pm.math.sqrt(dt) * pm.math.sqrt(pm.math.abs(beta31*(pow(x1,n1)/(pow(K1,n1)+pow(x1,n1))))+
                               pm.math.abs( gamma31*(pow(K1,n1)/(pow(K1,n1)+pow(x1,n1))))+
                               pm.math.abs( beta32*(pow(x2,n2)/(pow(K2,n2)+pow(x2,n2))))+
                               pm.math.abs( beta32*(pow(x2,n2)/(pow(K2,n2)+pow(x2,n2))))+
                               pm.math.abs(beta33*(pow(x3,n3)/(pow(K3,n3)+pow(x3,n3))))+
                               pm.math.abs(  gamma33*(pow(K3,n3)/(pow(K3,n3)+pow(x3,n3))))+
                               pm.math.abs(a3*x3))
        
        
        mu1 = F1
        mu2 = F2
        mu3 = F3
        sig1 = G1
        sig2 = G2
        sig3 = G3
        
        likelihood1 = pm.Normal("obs1", mu=mu1, sigma=sig1, observed=dx1)
        likelihood2 = pm.Normal("obs2", mu=mu2, sigma=sig2, observed=dx2)
        likelihood3 = pm.Normal("obs3", mu=mu3, sigma=sig3, observed=dx3)
        step = pm.step_methods.hmc.nuts.NUTS(target_accept  = 0.99)
        trace = sample(10000,step = step, return_inferencedata=True,tune=5000,chains=4)
        az.to_netcdf(trace, "trace_rep.nc")
        return trace



trace_cle = mcmc_model_cle(XX1, XX2,XX3,dXX1, dXX2,dXX3 ,dt)


def analysis_CLE(trace, true_values):
    #colume = list(trace.posterior.data_vars)
    colume = ['beta11','gamma11','beta12','gamma12','beta13','gamma13','beta21','gamma21','beta22','gamma22',
              'beta23','gamma23','beta33','gamma33','beta31','gamma31','beta32','gamma32',
              'a1','a2','a3']
    Mean = []
    Mode = []
    Sd = []
    Samples = []
    tune = 3000
    
    # Check if the length of true_values matches the e columns
    if len(true_values) != len(colume):
        raise ValueError("Length of true_values must match the length of 'colume'")
    
    for name in colume:
        Mean.append(az.summary(trace, kind="stats")['mean'][name])
        Sd.append(az.summary(trace, kind="stats")['sd'][name])
        
        sam = []
        for i in range(4):
            samples = trace.posterior[name][i][tune:]
            sam.append(samples)
        
        sam = np.array(sam).flatten()
        Samples.append(sam)
        
        counts, left = np.histogram(sam, bins=10000)
        l_max = np.argmax(counts)
        Mode.append((left[l_max] + left[l_max+1]) / 2)

    # Create the DataFrame for true values
    table = pd.DataFrame(index=colume, data=np.vstack([true_values, Mode, Mean, Sd]).T, columns=['true', 'mode', 'mean', 'std'])
    
    print(table)



true_values=[0,0,0,0,0,10,0,15,0,0,0,0,0,0,0,0,0,20,0.03,0.01,0.05]
analysis_CLE(trace_cle,true_values)

az.plot_trace(trace_cle,var_names= ['gamma13','gamma21','gamma32',
              'a1','a2','a3'])

