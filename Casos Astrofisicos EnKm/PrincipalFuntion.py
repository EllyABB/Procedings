import matplotlib.pyplot as plt
import numpy as np

Nrtotal = 1000
## rho_c:
## Simplemente porque en r=Rt, rho=0. Entonces 0=rho_c-C2 Rt - C4 Rt
def rho_c(Rt,c2,c4):
    return  c2 * Rt ** 2 + c4 * Rt ** 4
     

## mass_array : Retorna un arreglo. ra es un arreglo
def mass_array(ra,Rt,c2,c4):
    m=np.ones(len(ra))
    rhoc = rho_c(Rt,c2,c4)
    for i in range(len(ra)):
        if ra[i]<Rt:
            m[i] = 4.*np.pi * ra[i]**3 * ( (rhoc/3.) - (c2 * (ra[i]**2)/5.) - (c4 * (ra[i]**4)/7.) )
        else:
            m[i] = 4.*np.pi * Rt**3 * ( (rhoc/3.) - (c2 * (Rt**2)/5.) - (c4 * (Rt**4)/7.) )
    return m

# auxiliary funtion only to this part. Only used in the options of c2,c4
def rr(Rt):
    return np.linspace(0.001, Rt + Rt * 0.2, Nrtotal)

### Descartar casos con funtiones rho no decrecientes:
## Almenos en un 90 %
def val_decreasing(array):
    aux = (array == sorted(array, reverse=True)) #bool value
    if np.count_nonzero(aux) >= int(0.9*len(array)):
        return True
    else:
        return False
    
# here we make rho to be zero beyond the star radius    
def Rho_array(r,Rt,c2,c4):
    rho_central = rho_c(Rt,c2,c4)
    Rho_array = np.zeros(len(r))
    for i in range(len(r)):
        rho_aux = rho_central - c2 * r[i] ** 2 - c4 * r[i] ** 4
        if rho_aux >0:
            Rho_array[i]=rho_aux
        else:
            Rho_array[i]=0
    return Rho_array

# ******************************
# ***   Auxiliary functions  ***
# ******************************

# rho
# Ansatz for total energy density. Mejor que no sea un for aparte, y calcularlo punto a punto
def Rho_value(rm,Rt,c2,c4):
    if rm<Rt:
        out = rho_c(Rt,c2,c4) - c2 * rm ** 2 - c4 * rm ** 4
    else:
        out = 0
    if out <0:
        #print("Warning! funtion Rho_value is giving a negative value!")
        return nan
    else:
        return out


# **********************
# ***   A_function   ***
# **********************
# Radial metric function:
# A = (1-2m/r)^-1
# There is no problem if r is diff 0 but at r=0 we can use
# the deffinition of m :
#
# A = (1 - (2/r) * 4 pi r^3 [rho_c/3 - C2 r^2 / 5 - C4 r^4/7])^-1
#
#   = (1 - 8 pi r^2 [rho_c/3 - C2 r^2 / 5 - C4 r^4/7])^-1
#
# This last one, is only used at r=0 since outside the radius of
# the star the mass function doesn't have that form anymore

def A_function(r,m):
#   It isn't nessesary to have a condition form r>Rt
#   because m has it.
    if r == 0:
        return 1.0
    else:
        return r/(r - 2.0 * m )

def m_function(rm,Rt,c2,c4):
    rhoc = rho_c(Rt,c2,c4)
    if rm<Rt:
        m = 4.*np.pi * rm**3 * ( (rhoc/3.) - (c2 * (rm**2)/5.) - (c4 * (rm**4)/7.) )
    else:
        m = 4.*np.pi * Rt**3 * ( (rhoc/3.) - (c2 * (Rt**2)/5.) - (c4 * (Rt**4)/7.) )
    return m
# **********************************
# ***   RADIAL DERIVATIVE OF P   ***
# **********************************

# The radial derivative of P comes from
# the TOV equations.

def drp(rm, P,Rt,c2,c4):
    # d P = - [P + rho] [ m + 4 pi r^3 P] / [r(r-2m)]
    #  r
    #     = - [P + rho_c - C2 r^2 - C4 r^4] * [ 4 pi r^3 [rho_c/3 - C2 r^2 / 5 - C4 r^4/7] + 4 pi r^3 P] / [r(r-2m)]
    #
    #     = - 4 pi r^2 [P + rho_c - C2 r^2 - C4 r^4]  [ ee + P]  / [r - 2 *(4 pi r^3 [rho_c/3 - C2 r^2 / 5 - C4 r^4/7)]
    #
    #     = - 4 pi r [P + rho_c - C2 r^2 - C4 r^4]  [ ee + P]
    #                                                         / [1 - 8 pi r^2 ee]
    TOV_rho_c = rho_c(Rt,c2,c4)
    ee = TOV_rho_c / 3. - c2 * (rm ** 2) / 5. - c4 * (rm ** 4) / 7.
    a = P + TOV_rho_c - c2 * (rm ** 2) - c4 * (rm ** 4)
    b = 4. * np.pi * rm
    c = ee + P
    d = 1. - 8. * np.pi * (rm ** 2) * ee

    if d == 0.:
        #print("ojo, Problemas en drp. dividendo infinito")
        return 0.

    return - a * b * c / d



# *************************************
# ***   RADIAL DERIVATIVE OF rho0   ***
# *************************************
# The radial derivative of p0 comes from
# the definitions:
# rho = rho0(1+e) and de = (P/pho0^2) drho0
def drho0dr(rm, P, rho0,rho,c2,c4,Rt):
    # d rho0 = rho0 * d rho / [P+rho] = rho0 [-C1 -2*C2*r-3*C3*r^2] / [P+rho]
    #  r
    if P==0. and rho == 0.:
        #print("ojo, rho y p en drho0dr son nulos,vs infinita")
        return 1. # Si es cero, obtendría una divergencia en vs

    d = rho0 * (-2. * c2 * rm - 4. * c4 * (rm ** 3)) / (P + rho)
    
    if rm < Rt:
        return d
    else:
        return 0

# *********************************************
# ***   Specific internal energy function   ***
# *********************************************
# We have: rho = rho0(1+e) This implies: e = rho/rho0 - 1
def e_function(rho, rho0):
    return (rho / rho0 - 1.)

## Funcion principal:
def principal_funtion(Rt,c2,c4,p0,e0):
    #print("entrando a funcion principal")

    # SURFACE PARAMETERS
    # Initialize flag and surface position.
    # hay dos hipersuperficies. La de rho0=0 y cuando p=0. Por eso 2 flags
    foundsurf = False
    flagPcero = False
    found_P_null = False
    irad = 0
    fluid_atmos = 1e-3
    R_p=np.nan

    ## Inicializar arreglos:
    """
    No utilizo esta forma, porque r_a corre de una forma extraña
    para solucionar la integración.
    r_a = rr(Rt) # rr
    rho_g = Rho_array(r_a,Rt,c2,c4)
    m_a = mass_function(r_a, Rt, c2, c4)
    A_g = A_function(r_a,m_a)
    """

    r_a   = np.ones(Nrtotal)
    rho_a = np.ones(Nrtotal)
    e_a = np.ones(Nrtotal)
    m_a   = np.ones(Nrtotal)
    A_a   = np.ones(Nrtotal)

    P_a      = np.ones(Nrtotal)
    rho0_a   = np.ones(Nrtotal)
    
    Omega    = np.ones(Nrtotal)      ###### Omega = P / rho 0
    fluid_vs = np.ones(Nrtotal)

    ## Inicializar constantes:
    rhoc  = rho_c(Rt,c2,c4)
    rho0c = rhoc/(1. + e0)
    #print("rhoc",rhoc)
    #h0    = 1. + e0 + p0*(1.+e0)/rhoc
    vs0   = np.sqrt(2.0*np.pi*(p0+rhoc)*(p0+rhoc/3.)/c2 ) #np.sqrt(2.*np.pi*(1. + e0)*(p0 + rhoc/3.)*(p0 + rhoc)**2 / (h0*rhoc*c2))

    TOV_rad2 = 0
    imin = 1
    dr = (Rt + Rt * 0.5) / Nrtotal
    half = 0.5

    ## Valores en el centro:
    r_a[0]   = 0.0
    m_a[0]   = 0.0
    A_a[0]   = 1.0
    P_a[0]   = p0
    rho_a[0]      = rhoc
    rho0_a[0]     = rho0c
    
    e_a[0] = e0     
    Omega[0] = p0/rho_a[0]
    fluid_vs[0] = vs0
    


    # ***********************
    # ***   INTEGRATION   ***
    # ***********************
    # We solve the system of equations using fourth
    # order Runge--Kutta.
#   for i in range(imin, Nrtotal):
    


    for i in range(imin, Nrtotal):

        if rho0_a[i] == 0 and P_a[i] != 0:
            return
 
        if (i == 1):
            delta = half * dr
            r0 = 0.

            # Values that evolve.
            rho0 = rho0c
            P0 = p0

            #fluid_vs[i] = vs0
            #Omega[i] = P0 / rho0
            r_a[i] = delta
            
            

        else:
            delta = dr
            rho0 = rho0_a[i - 1]
            P0 = P_a[i - 1]
            r0 = r_a[i - 1]

            r_a[i] = dr+r0

        
        # We only solve the equations inside the star.
        if (found_P_null == False):
            # I) First Runge-Kutta step.
            rm = r0
            rho0_rk = rho0
            P0_rk = P0

            kp1 = delta * drp(rm, P0_rk, Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr1 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c4,Rt)


            # II) Second Runge-Kutta step.
            rm = r0 + half * delta

            P0_rk = P0 + half * kp1
            rho0_rk = rho0 + half * kr1

            kp2 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr2 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c4,Rt)

            # III) Third Runge-Kutta step.

            P0_rk = P0 + half * kp2
            rho0_rk = rho0 + half * kr2

            kp3 =  delta * drp(rm, P0_rk,Rt, c2, c4)
            rho =  Rho_value(rm,Rt,c2,c4)
            kr3 =  delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c4,Rt)

            # IV) Fourth Runge-Kutta step.

            rm = r0 + delta

            P0_rk = P0 + kp3
            rho0_rk = rho0 + kr3

            kp4 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr4 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c4,Rt)

            # Advance

            # Advance eho0 to next grid point.
            rho0_a[i] = rho0 + (kr1 + 2. * (kr2 + kr3) + kr4) / 6.

            # Fill extra arrays.
            m_a[i] = m_function(r_a[i],Rt,c2,c4)
            A_a[i] = A_function(r_a[i], m_a[i])
            rho_a[i] = Rho_value(r_a[i],Rt,c2,c4)
            
            e_a[i] = rho_a[i]/rho0_a[i] - 1
            

            # If the P0 is positive update the pressure.
            Pi = P0 + (kp1 + 2. * (kp2 + kp3) + kp4) / 6.
            #print("pi:",Pi)
            #print("p0:",P0)
            #print("other:",(2. * (kp2 + kp3) + kp4) / 6)
            

                

            if (P0 > 0.):# and (rm<Rt):
                P_a[i] = Pi
                Omega[i] = P_a[i] / rho0_a[i]
                #print ("e_function(rho_a[i], rho0_a[i])",e_function(rho_a[i], rho0_a[i]))    
                #if e_function(rho_a[i], rho0_a[i])<0:
                    #print("Carefull This case has negative e")
                # Otherwise, we set the pressure to zero.
            else:
                P_a[i] = 0.
                Omega[i] = 0.
                #print(r_a[i-1])
                R_p=r_a[i-1]

                # Set flag to true and save this position.
                found_P_null = True
                irad = i - 1

                # Find the position using linear extrapolation from previous two points.
                rad_P_null = r_a[irad - 1] + dr * P_a[irad - i] / (P_a[irad] - P_a[irad - 1])
                #print("Radio en que la presión se anula:",rad_P_null)
                if P0<0.1:
                	flagPcero=True

            # Tanto si se anula P como no, se vale esta ecuacion para la vs:
            fluid_vs[i] = np.sqrt(abs((P_a[i-1]-P_a[i])/(rho_a[i-1]-rho_a[i])))

        # We only solve the equations inside the star.
        elif (foundsurf == False):
            P0 = 0.
            P_a[i] = 0.
            Omega[i] = 0.

            # I) First Runge-Kutta step.
            rm = r0
            P0_rk = P0
            rho0_rk = rho0

            kp1 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr1 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c4,Rt)

            # II) Second Runge-Kutta step.
            rm      = r0   + half * delta
            P0_rk   = P0   + half * kp1
            rho0_rk = rho0 + half * kr1

            kp2 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr2 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c4,Rt)

            # III) Third Runge-Kutta step.
            P0_rk   = P0 + half * kp2
            rho0_rk = rho0 + half * kr2

            kp3 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr3 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c4,Rt)

            # IV) Fourth Runge-Kutta step.
            rm      = r0 + delta
            P0_rk   = P0 + kp3
            rho0_rk = rho0 + kr3

            kp4 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm, Rt, c2, c4)
            kr4 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c4,Rt)

            # Advance variables to next grid point.
            rho0_a[i] = rho0 + (kr1 + 2. * (kr2 + kr3) + kr4) / 6.

            # Advance Extra arrays
            m_a[i]  = m_function(r_a[i],Rt,c2,c4)
            A_a[i]  = A_function(rm, m_a[i])
            rho_a[i] = Rho_value(r_a[i],Rt,c2,c4)
            
            e_a[i] = rho_a[i]/rho0_a[i] - 1.

            # Tanto si se anula P como no, se vale esta ecuacion para la vs:
            fluid_vs[i] = np.sqrt(abs((P_a[i-1]-P_a[i])/(rho_a[i-1]-rho_a[i])))

            # Exterior of the star.
            if (rho0_a[i] <= fluid_atmos or rho0_a[i] > rho0_a[i - 1] or rho_a[i] <= fluid_atmos):
                #           Set flag to true and save position
                #           of last grid point inside star.
                foundsurf = True
                irad = i - 1

                # Find star radius using linear extrapolation from previous two points.
                TOV_rad = r_a[irad - 1] + dr * rho0_a[irad - i] / (rho0_a[irad] - rho0_a[irad - 1])
                TOV_rad2 = r_a[i]
                #print("El radio interpolado es:",TOV_rad)
                #print("El radio solito es:",TOV_rad2)

                #           Set fluid density equal to zero.
                rho0_a[i] = 0.
                rho_a[i] = 0.

        else:
            m_a[i]=m_function(r_a[i],Rt,c2,c4)
            A_a[i] = A_function(r_a[i],m_a[i])
            P_a[i] = 0.
            rho0_a[i] = 0.
            rho_a[i] = 0.
            e_a[i] = 0.
            Omega[i] = 0.
            fluid_vs[i] = 0.

        """ 
        No voy a poner cantidades fantasmas.
        Esto si se debe poner en fortran.
        rr[0] = rr[1]
        A_g[0] = A_g[1]
        P_g[0] = P_g[1]
        rho0_g[0] = rho0_g[1]
        rho_g[0] = rho_g[1]
        Omega_TOV2[0] = Omega_TOV2[1]
        fluid_vs[0] = fluid_vs[1]
        """

    #if flagPcero==False:
    #	return

    return (r_a, m_a, A_a, P_a, rho_a, rho0_a, Omega, fluid_vs,e_a,R_p)






## Funcion principal2:
## 
def principal_funtion2(Rt,c2,c4,p0,e0,Nrtotal,dr):
    #print("entrando a funcion principal")

    # SURFACE PARAMETERS
    # Initialize flag and surface position.
    # hay dos hipersuperficies. La de rho0=0 y cuando p=0. Por eso 2 flags
    foundsurf = False
    flagPcero = False
    found_P_null = False
    irad = 0
    fluid_atmos = 1e-3

    ## Inicializar arreglos:
    """
    No utilizo esta forma, porque r_a corre de una forma extraña
    para solucionar la integración.
    r_a = rr(Rt) # rr
    rho_g = Rho_array(r_a,Rt,c2,c4)
    m_a = mass_function(r_a, Rt, c2, c4)
    A_g = A_function(r_a,m_a)
    """

    r_a   = np.ones(Nrtotal)
    rho_a = np.ones(Nrtotal)
    e_a = np.ones(Nrtotal)
    m_a   = np.ones(Nrtotal)
    A_a   = np.ones(Nrtotal)

    P_a      = np.ones(Nrtotal)
    rho0_a   = np.ones(Nrtotal)
    
    Omega    = np.ones(Nrtotal)      ###### Omega = P / rho 0
    fluid_vs = np.ones(Nrtotal)

    ## Inicializar constantes:
    rhoc  = rho_c(Rt,c2,c4)
    rho0c = rhoc/(1. + e0)
    #print("rhoc",rhoc)
    #h0    = 1. + e0 + p0*(1.+e0)/rhoc
    vs0   = np.sqrt(2.0*np.pi*(p0+rhoc)*(p0+rhoc/3.)/c2 ) #np.sqrt(2.*np.pi*(1. + e0)*(p0 + rhoc/3.)*(p0 + rhoc)**2 / (h0*rhoc*c2))

    TOV_rad2 = 0
    imin = 1
    #dr = (Rt + Rt * 0.5) / Nrtotal
    half = 0.5

    ## Valores en el centro:
    r_a[0]   = 0.0
    m_a[0]   = 0.0
    A_a[0]   = 1.0
    P_a[0]   = p0
    rho_a[0]      = rhoc
    rho0_a[0]     = rho0c
    
    e_a[0] = e0     
    Omega[0] = p0/rho_a[0]
    fluid_vs[0] = vs0
    


    # ***********************
    # ***   INTEGRATION   ***
    # ***********************
    # We solve the system of equations using fourth
    # order Runge--Kutta.
#   for i in range(imin, Nrtotal):
    


    for i in range(imin, Nrtotal):

        if rho0_a[i] == 0 and P_a[i] != 0:
            return
 
        if (i == 1):
            delta = half * dr
            r0 = 0.

            # Values that evolve.
            rho0 = rho0c
            P0 = p0

            #fluid_vs[i] = vs0
            #Omega[i] = P0 / rho0
            r_a[i] = delta
            
            

        else:
            delta = dr
            rho0 = rho0_a[i - 1]
            P0 = P_a[i - 1]
            r0 = r_a[i - 1]

            r_a[i] = dr+r0

        
        # We only solve the equations inside the star.
        if (found_P_null == False):
            # I) First Runge-Kutta step.
            rm = r0
            rho0_rk = rho0
            P0_rk = P0

            kp1 = delta * drp(rm, P0_rk, Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr1 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c4,Rt)


            # II) Second Runge-Kutta step.
            rm = r0 + half * delta

            P0_rk = P0 + half * kp1
            rho0_rk = rho0 + half * kr1

            kp2 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr2 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c4,Rt)

            # III) Third Runge-Kutta step.

            P0_rk = P0 + half * kp2
            rho0_rk = rho0 + half * kr2

            kp3 =  delta * drp(rm, P0_rk,Rt, c2, c4)
            rho =  Rho_value(rm,Rt,c2,c4)
            kr3 =  delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c4,Rt)

            # IV) Fourth Runge-Kutta step.

            rm = r0 + delta

            P0_rk = P0 + kp3
            rho0_rk = rho0 + kr3

            kp4 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr4 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c4,Rt)

            # Advance

            # Advance eho0 to next grid point.
            rho0_a[i] = rho0 + (kr1 + 2. * (kr2 + kr3) + kr4) / 6.

            # Fill extra arrays.
            m_a[i] = m_function(r_a[i],Rt,c2,c4)
            A_a[i] = A_function(r_a[i], m_a[i])
            rho_a[i] = Rho_value(r_a[i],Rt,c2,c4)
            
            e_a[i] = rho_a[i]/rho0_a[i] - 1
            

            # If the P0 is positive update the pressure.
            Pi = P0 + (kp1 + 2. * (kp2 + kp3) + kp4) / 6.
            #print("pi:",Pi)
            #print("p0:",P0)
            #print("other:",(2. * (kp2 + kp3) + kp4) / 6)
            

                

            if (P0 > 0.):# and (rm<Rt):
                P_a[i] = Pi
                Omega[i] = P_a[i] / rho0_a[i]
                #print ("e_function(rho_a[i], rho0_a[i])",e_function(rho_a[i], rho0_a[i]))    
                #if e_function(rho_a[i], rho0_a[i])<0:
                    #print("Carefull This case has negative e")
                # Otherwise, we set the pressure to zero.
            else:
                P_a[i] = 0.
                Omega[i] = 0.
                #print(r_a[i-1])

                # Set flag to true and save this position.
                found_P_null = True
                irad = i - 1

                # Find the position using linear extrapolation from previous two points.
                rad_P_null = r_a[irad - 1] + dr * P_a[irad - i] / (P_a[irad] - P_a[irad - 1])
                #print("Radio en que la presión se anula:",rad_P_null)
                if P0<0.1:
                	flagPcero=True

            # Tanto si se anula P como no, se vale esta ecuacion para la vs:
            fluid_vs[i] = np.sqrt(abs((P_a[i-1]-P_a[i])/(rho_a[i-1]-rho_a[i])))

        # We only solve the equations inside the star.
        elif (foundsurf == False):
            P0 = 0.
            P_a[i] = 0.
            Omega[i] = 0.

            # I) First Runge-Kutta step.
            rm = r0
            P0_rk = P0
            rho0_rk = rho0

            kp1 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr1 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c4,Rt)

            # II) Second Runge-Kutta step.
            rm      = r0   + half * delta
            P0_rk   = P0   + half * kp1
            rho0_rk = rho0 + half * kr1

            kp2 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr2 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c4,Rt)

            # III) Third Runge-Kutta step.
            P0_rk   = P0 + half * kp2
            rho0_rk = rho0 + half * kr2

            kp3 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm,Rt,c2,c4)
            kr3 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c4,Rt)

            # IV) Fourth Runge-Kutta step.
            rm      = r0 + delta
            P0_rk   = P0 + kp3
            rho0_rk = rho0 + kr3

            kp4 = delta * drp(rm, P0_rk,Rt, c2, c4)
            rho = Rho_value(rm, Rt, c2, c4)
            kr4 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c4,Rt)

            # Advance variables to next grid point.
            rho0_a[i] = rho0 + (kr1 + 2. * (kr2 + kr3) + kr4) / 6.

            # Advance Extra arrays
            m_a[i]  = m_function(r_a[i],Rt,c2,c4)
            A_a[i]  = A_function(rm, m_a[i])
            rho_a[i] = Rho_value(r_a[i],Rt,c2,c4)
            
            e_a[i] = rho_a[i]/rho0_a[i] - 1.

            # Tanto si se anula P como no, se vale esta ecuacion para la vs:
            fluid_vs[i] = np.sqrt(abs((P_a[i-1]-P_a[i])/(rho_a[i-1]-rho_a[i])))

            # Exterior of the star.
            if (rho0_a[i] <= fluid_atmos or rho0_a[i] > rho0_a[i - 1] or rho_a[i] <= fluid_atmos):
                #           Set flag to true and save position
                #           of last grid point inside star.
                foundsurf = True
                irad = i - 1

                # Find star radius using linear extrapolation from previous two points.
                TOV_rad = r_a[irad - 1] + dr * rho0_a[irad - i] / (rho0_a[irad] - rho0_a[irad - 1])
                TOV_rad2 = r_a[i]
                #print("El radio interpolado es:",TOV_rad)
                #print("El radio solito es:",TOV_rad2)

                #           Set fluid density equal to zero.
                rho0_a[i] = 0.
                rho_a[i] = 0.

        else:
            m_a[i]=m_function(r_a[i],Rt,c2,c4)
            A_a[i] = A_function(r_a[i],m_a[i])
            P_a[i] = 0.
            rho0_a[i] = 0.
            rho_a[i] = 0.
            e_a[i] = 0.
            Omega[i] = 0.
            fluid_vs[i] = 0.

        """ 
        No voy a poner cantidades fantasmas.
        Esto si se debe poner en fortran.
        rr[0] = rr[1]
        A_g[0] = A_g[1]
        P_g[0] = P_g[1]
        rho0_g[0] = rho0_g[1]
        rho_g[0] = rho_g[1]
        Omega_TOV2[0] = Omega_TOV2[1]
        fluid_vs[0] = fluid_vs[1]
        """

    #if flagPcero==False:
    #	return

    return (r_a, m_a, A_a, P_a, rho_a, rho0_a, Omega, fluid_vs,e_a)


