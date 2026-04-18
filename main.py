# This is the main section of code containing the critical functions

import numpy as np
import pyfluids as pf

from pyfluids import Fluid, FluidsList, HumidAir, Input, InputHumidAir

FLUID = Fluid(FluidsList.Helium)   

def EOSsolv(T, P, FLUID, V = None):

    FLUID.update(Input.temperature(T), Input.pressure(P))

    class states:
        def __init__(self):
            
            self.T      = T
            self.P      = P
            self.rho    = FLUID.density

            self.Z      = FLUID.compressibility
            self.k      = FLUID.conductivity
            self.mu     = FLUID.dynamic_viscosity
            self.nu     = FLUID.kinematic_viscosity

            self.h      = FLUID.enthalpy
            self.s      = FLUID.entropy
            self.Pr     = FLUID.prandtl
            self.Cp     = FLUID.specific_heat
            self.v      = FLUID.specific_volume

            self.V      = V

    out = states()  

    return out

def partDiff(T_in, P_in, dT, dP, FLUID):
    # Jacobian like gradient based differancing, Based on paper from (Parisi, 2020)

    T   = np.zeros(5)
    P   = np.zeros(5)
    rho = np.zeros(5)
    h   = np.zeros(5)
    s   = np.zeros(5)

    # Define ficticious points
    T[0] = T_in
    P[0] = P_in
    T[1] = T_in + dT
    P[1] = P_in
    T[2] = T_in
    P[2] = P_in + dP

    for i in range(0,3):

        dat = EOSsolv(T[i],P[i],FLUID)

        rho[i]  = dat.rho
        h[i]    = dat.h
        s[i]    = dat.s
        
    # Defining constant entropy and ethalpy conditions
    Kd = (s[1] - s[0])/(s[2] - s[0])
    Ke = (h[2] - h[0])/(h[1] - h[0])

    def linSolv(val, Kd, Ke):
        val[3] = val[0] + Kd*(val[2] - val[0])
        val[4] = val[0] + Ke*(val[1] - val[0])
        return val

    T   = linSolv(T, Kd, Ke)
    P   = linSolv(P, Kd, Ke)
    rho = linSolv(rho, Kd, Ke)
    h   = linSolv(h, Kd, Ke)
    s   = linSolv(s, Kd, Ke)

    class deriv:
        def __init__(self):
            self.P      = P[0]
            self.T      = T[0]
            self.rho    = rho[0]
            self.h      = h[0]
            self.s      = s[0]
            self.dT     = dT
            self.dP     = dP
            # Defining partial derivatives
            self.dPdh   = (P[1] - P[3])/(h[1] - h[3])
            self.dPds   = (P[4] - P[2])/(s[4] - s[2])
            self.dTdh   = (T[1] - T[0])/(h[1] - h[0])
            self.dTdP   = (T[4] - T[2])/(P[4] - P[2])
            self.dhdrho = (h[1] - h[3])/(rho[1] - rho[3])
            self.dPdrho = (P[1] - P[3])/(rho[1] - rho[3])
            # Defining fluid properties
            self.a      = np.sqrt(self.dPdrho)
            self.gamma  = (self.rho/self.P)*self.dPdrho

    deriv = deriv()
    return deriv

def invsEOS(Type, h_t, h_t_is, prev, maxiter = 200, htol = 1e-3, stol = 1e-3, V = None, m_dot = None, A_ref = None):
    ## This function perform inversion of fluid EOS functions provided by pyfluids

    # Initialize
    T_guess1 = prev.T
    P_guess1 = prev.P
    dh      = np.inf
    ds      = np.inf
    count = 0

    def calcV(V,m_dot,A_ref,rho):
        # Checking condition to solve dynamics / statics
        # if m_dot and A_ref is known this will provide a direct solve
        if m_dot != None and A_ref != None:
            V = m_dot / (datJ.rho * A_ref)
        # if V is provided rather than m_dot and A_ref, then V is use,
        # However, V alone will not account for density change hence mass
        # flow will not be conserved, must be checked after run.
        elif V != None:
            V = V
        else:
            print(f'Error:  Velocity information must be provided for solve, either V must be given explicitly or m_dot and A_ref')
            quit()
        return V

    def Checkiter(count,maxiter):
        # Checks for divergence in differencing method.
        if count >= maxiter:
                    print(f'Error: Solution cannot be converged with maxiter = {maxiter}, exiting program')
                    quit()
        return 

    # Defining updating condition 1:
    def upCond1(P, dPdh, dPds, dh, ds):
        P_tar = P + dPdh*dh + dPds*ds
        return P_tar
    # Defining updating condition 2:
    def upCond2(T, dTdh, dTdP, dh, dP):
        T_tar = T + dTdh*dh + dTdP*dP
        return T_tar

    if Type == 'IS':
        # Define first the isentropic condtion target
        s_tar = prev.s
        # Initialize 
        T_j  = T_guess1
        P_j  = P_guess1
        while abs(dh) >= htol or abs(ds) >= stol:
        
            datJ    = EOSsolv(T_j, P_j, FLUID)
            deriv   = partDiff(T_j, P_j, 1e-4, 1, FLUID)

            V = calcV(V,m_dot,A_ref,datJ.rho)

            # Defineing target enthalpy (with dynamics)
            h_tar = h_t - 0.5*V**2

            # Determining residuals for updating condtions
            dh = h_tar - datJ.h
            ds = s_tar - datJ.s
            # Conditional update
            P_tar = upCond1(P_j, deriv.dPdh, deriv.dPds, dh, ds) 
            dP = P_tar - P_j
            T_tar = upCond2(T_j, deriv.dTdh, deriv.dTdP, dh, dP)
            # Iterate to next step
            count = count + 1
            T_j = T_tar
            P_j = P_tar
            Checkiter(count,maxiter)

    elif Type == 'non-IS':
        # Define first the isentropic reference point for differencing
        s_tar_is = prev.s
        # Initialize 
        T_j_is  = T_guess1
        P_j_is  = P_guess1
        dh_is   = dh
        ds_is   = ds
        # Establish isentropic refence point for P_is, T_is
        while abs(dh_is) >= htol or abs(ds_is) >= stol:

            datJ    = EOSsolv(T_j_is, P_j_is, FLUID)
            deriv   = partDiff(T_j_is, P_j_is, 1e-4, 1, FLUID)

            V = calcV(V,m_dot,A_ref,datJ.rho)
            
            # Defining dynamic / second target
            h_tar_is = h_t_is - 0.5*V**2

            # Determining residuals for isentropic reference point
            dh_is = h_tar_is - datJ.h
            ds_is = s_tar_is - datJ.s

            # establish new iteration point
            P_tar_is = upCond1(P_j_is, deriv.dPdh, deriv.dPds, dh_is, ds_is)
            
            dP_is = P_tar_is - P_j_is
            T_tar_is = upCond2(T_j_is, deriv.dTdh, deriv.dTdP, dh_is, dP_is)

            # iterating to next step
            count = count + 1
            T_j_is = T_tar_is
            P_j_is = P_tar_is

            Checkiter(count,maxiter)
        
        # once isentropic reference is converged move to real point with this condition
        P_tar = P_j_is
        P_j = P_j_is
        T_j = T_j_is

        while abs(dh) >= htol:

            datJ    = EOSsolv(T_j, P_j, FLUID)
            deriv   = partDiff(T_j, P_j, 1e-4, 1, FLUID)

            V = calcV(V,m_dot,A_ref,datJ.rho)
            
            # Defining dynamic / second target
            h_tar = h_t - 0.5*V**2

            # Determining residuals for real point
            dh = h_tar - datJ.h

            # establish new iteration point
            dP = P_tar - P_j
            T_tar = upCond2(T_j, deriv.dTdh, deriv.dTdP, dh, dP)
            # iterating to next step
            count = count + 1
            T_j = T_tar

            Checkiter(count,maxiter)
        
    static  = EOSsolv(T_j, P_j, FLUID, V = V)
    deriv   = partDiff(T_j, P_j, 1e-4, 1, FLUID)

    return static, deriv

def stagSolv(static, V):
    # solves for stagnation / total conditions for given static and velocities

    h_t = static.h + 0.5*V**2
    total, _ = invsEOS('IS', h_t, h_t, static, V = 0)

    return total


prev = EOSsolv(284, 1e5, FLUID)

static, deriv   = invsEOS('non-IS', prev.h+99000, prev.h+91000, prev, V = 380)
total           = stagSolv(static, static.V)
print(static.__dict__)
# print(derivs.__dict__)