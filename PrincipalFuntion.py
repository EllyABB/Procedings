import matplotlib.pyplot as plt
import numpy as np
debug = False


# ******************************
# ***   Auxiliary functions  ***
# ******************************

## Funcion auxiliar rho_c
## Da el valor de la densidad central dado Rt c2, c3 y c4.
## Simplemente porque en r=Rt, rho=0; entonces 0 = rho_c - C2*Rt - C4*Rt
def rho_c(Rt,c2,c3,c4):
    return  c2*Rt**2 + c3*Rt**3 + c4*Rt**4
     

# Funcion auxiliar rho_value
# Se calcula rho, la densidad de energía total punto a punto
# Entonces, dado el radio de la estrella, es un valor diferente afuera y adentro
def rho_value(rm,Rt,c2,c3,c4):
    if rm<Rt:
        out = rho_c(Rt,c2,c3,c4) - c2*rm**2 - c3*rm**3 - c4*rm**4
    else:
        out = 0

    if out <0:
        print("Warning! Funtion Rho_value is giving a negative value!")
        return nan
    else:
        return out


# Función auxiliar A_function 
# Calcula la función métrica A:      A = (1-2m/r)^-1
def A_function(r,m):
    if r == 0:
        return 1.0
    else:
        return r/(r - 2.0 * m )

    
# Función auxiliar m_funtion 
# Calcula la función de masa m:      m = 4pi \int rho(r) r^2 dr
def m_function(rm,Rt,c2,c3,c4):
    rhoc = rho_c(Rt,c2,c3,c4)
    if rm<Rt:
        m = 4.*np.pi * rm**3 * ( (rhoc/3.) - (c2 * (rm**2)/5.) - (c3 * (rm**3)/6.)  - (c4 * (rm**4)/7.) )
    else:
        m = 4.*np.pi * Rt**3 * ( (rhoc/3.) - (c2 * (Rt**2)/5.) - (c3 * (Rt**3)/6.)   - (c4 * (Rt**4)/7.) )
    return m



# ******************************
# *** Funciones Principales  ***
# ******************************

# Derivada radial de P 
# TOV equation.
# Se puede poner explicitamente la forma funcional de m y rho.
# Esto para eliminar el problema en r=0. d_{r} P = 0 en r=0.
# 
# d P = - [P + rho] [ m + 4 pi r^3 P] / [r(r-2m)]
#  r
#     = - [P + rho_c - C2 r^2 - C4 r^4] * [ 4 pi r^3 [rho_c/3 - C2 r^2 / 5 - C4 r^4/7] + 4 pi r^3 P] / [r(r-2m)]
#
#     = - 4 pi r^2 [P + rho_c - C2 r^2 - C4 r^4]  [ ee + P ]  / [r - 2 *(4 pi r^3 [rho_c/3 - C2 r^2 / 5 - C4 r^4/7)]
#
#     = - 4 pi r [P + rho_c - C2 r^2 - C4 r^4]  [ ee + P ]  
#                                                           /  [ 1 - 8 pi r^2 ee ]
    
def drp(rm, P,Rt,c2,c3,c4):
    TOV_rho_c = rho_c(Rt,c2,c3,c4) 

    ee = TOV_rho_c/3. - c2*(rm**2)/5. - c3*(rm**3)/6. - c4*(rm**4)/7.
    a = P + TOV_rho_c - c2*(rm**2) - c3*(rm**3) - c4*(rm**4)
    b = 4. * np.pi * rm
    c = ee + P
    d = 1. - 8. * np.pi * (rm ** 2) * ee

    if d == 0.:
        print("Warning, Problemas en drp. dividendo infinito")
        return 0.

    return - a * b * c / d



# Derivada radial de rho0, la densidad de energía en reposo.
# Viene de rho = rho0(1+e) y de = (P/pho0^2) drho0
def drho0dr(rm, P, rho0,rho,c2,c3,c4,Rt):
    # d rho0 = rho0 * d rho / [P+rho] = rho0 [-C1 -2*C2*r-3*C3*r^2] / [P+rho]
    #  r

    if P==0. and rho == 0.:
        print("Warning. Dividiendo por infinito. P y rho nulos!")
        print("Warning. Funcion drho0 dr")
        return 1.

    d = rho0 * (-2.*c2*rm - 3.*c3*rm**2 - 4.*c4*(rm**3)) / (P + rho)
    
    if rm < Rt:
        return d
    else:
        return 0

# Energía interna específica.
# Devido a: rho = rho0(1+e) Entonces: e = rho/rho0 - 1
# Solo se usa como verificador para que sea positiva.
def e_function(rho, rho0):

    if (rho==0. and rho0==0.) :
        return 0.
    else:
        return ( (rho / rho0) - 1.)





# ******************************
# ***      Funcion BASE      ***
# ******************************


def principal_funtion(Rt,c2,c3,c4,p0,e0):
    print("Entrando a función principal") if debug == True else None

    # SURFACE PARAMETERS
    # Initialize flag and surface position.
    # Hay dos hipersuperficies. 
    foundsurf = False     # Superficie en la que rho = 0
    found_P_null = False  # Superficie en la que p=0

    irad_r = 0      # Heredado de Ollin. Sirve para guardar donde es el punto i del radio de la estrella.   
    irad_p = 0      #                    Sirve para guardar donde es el punto i donde la presion se anula
    Nrtotal = 1000
    imin = 1        # El código se adapta al Código de Ollinsphere.
                    # Entonces, el ciclo inicia en i=1. Ahí el paso es dr/2 
                    # En i=0 pongo los valores cuando r = 0, que en nuestro caso, 
                    # NO implica divergencias. (ver pdf)

    dr = (Rt + Rt * 0.5) / Nrtotal    # Esto es solo para que paso sea tal que llegue más afuera del radio
                                      # de la estrella.
    half = 0.5   # Así se trabaja en fortran, asi decidi manejarlo acá


    ## Inicializar arreglos:
    r_a   = np.ones(Nrtotal)

    rho_a = np.ones(Nrtotal)
    e_a   = np.ones(Nrtotal)
    m_a   = np.ones(Nrtotal)
    A_a   = np.ones(Nrtotal)

    P_a      = np.ones(Nrtotal)
    rho0_a   = np.ones(Nrtotal)
    
    Omega    = np.ones(Nrtotal)      ###### Omega = P / rho 0
    fluid_vs = np.ones(Nrtotal)

    ## Inicializar constantes en el centro
    rhoc  = rho_c(Rt,c2,c3,c4)

    rho0c = rhoc/(1. + e0)
    vs0   = np.sqrt(2.0*np.pi*(p0+rhoc)*(p0+rhoc/3.)/c2 ) 

    
    fluid_atmos = 1e-3*rho0c * 0.0   # Solo se utiliza para decidir cuando rho total es negativa. 
                                     # No hay atmosfera en este código!
    

    ## Valores en el centro: (i=0)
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
    # order Runge-Kutta.


    for i in range(imin, Nrtotal):

        if rho_a[i] == 0 and P_a[i] != 0:
            print("Waring. La presion se anula fuera del radio de la estrella") if debug else None
            return
 
        if (i == 1):
            r0 = 0.                 # r0 es el paso anterior.

            delta = half * dr       # El primer paso es dr/2
            r_a[i] = delta

            # Variables a solucionar
            rho0 = rho0c
            P0 = p0
        
        else:
            delta = dr              # Despues se avanza normal
            r0 = r_a[i - 1]
            r_a[i] = dr + r0

            rho0 = rho0_a[i - 1]
            P0 = P_a[i - 1]
  
            if (P_a[i-1]<0): P_a[i-1], P_a[i], P0 = 0.,0.,0.,

        
        # We only solve the equations inside the star.
        # Sección 1: (Núcleo):
        if (found_P_null == False):
            # I) First Runge-Kutta step.
            rm = r0
            rho0_rk = rho0
            P0_rk = P0

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr1 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c3, c4,Rt)
            kp1 = delta * drp(rm, P0_rk, Rt, c2, c3, c4)


            # II) Second Runge-Kutta step.
            rm      = r0   + half * delta
            rho0_rk = rho0 + half * kr1
            P0_rk   = P0   + half * kp1

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr2 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c3,c4,Rt)
            kp2 = delta * drp(rm, P0_rk,Rt, c2, c3,c4)

            # III) Third Runge-Kutta step.

            rho0_rk = rho0 + half * kr2
            P0_rk   = P0   + half * kp2

            rho =  rho_value(rm,Rt,c2,c3,c4)
            kr3 =  delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2,c3, c4,Rt)
            kp3 =  delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # IV) Fourth Runge-Kutta step.

            rm = r0 + delta

            rho0_rk = rho0 + kr3
            P0_rk = P0 + kp3

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr4 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2,c3, c4,Rt)
            kp4 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # Advance

            # Advance eho0 to next grid point.
            rho0_a[i] = rho0 + (kr1 + 2. * (kr2 + kr3) + kr4) / 6.
            Pi = P0 + (kp1 + 2. * (kp2 + kp3) + kp4) / 6.

            # Fill extra arrays.
            m_a[i] = m_function(r_a[i],Rt,c2,c3,c4)
            A_a[i] = A_function(r_a[i], m_a[i])
            rho_a[i] = rho_value(r_a[i],Rt,c2,c3,c4)
            
            e_a[i] = e_function(rho_a[i], rho0_a[i])
            
                

            if (P0 > 0. and r_a[i]<=Rt):
                P_a[i] = Pi
                Omega[i] = P_a[i] / rho0_a[i]
                if e_a[i]<0:
                    print(f"Carefull. The radius {r_a[i]} has negative Specific energy e") if debug else None
            else:
                P_a[i] = 0.
                Omega[i] = 0.
                
                print("The radial point where p=0 is:", r_a[i-1]) if debug == True else None

                # Set flag to true and save this position.
                found_P_null = True
                irad_p = i - 1

                # Find the position using linear extrapolation from previous two points.
                rad_P_null = r_a[irad_p - 1] + dr * P_a[irad_p - 1] / (P_a[irad_p] - P_a[irad_p - 1])
                rP = r_a[i]
                print("Radio en que la presión se anula extrapolando:",rad_P_null) if debug == True else None
                print("Radio en que la presión se anula sin extrap:",rP) if debug == True else None
                if r_a[i]>=Rt: # Este if es para que salte directamente a la parte donde está la sup.
                        foundsurf = True

                    

        # We only solve the equations inside the star.
        # Seccion 2. Polvo. Solo la densidad de energia. La presión es cero.
        # Si es correcto calcular así la densidad de energia en reposo rho0?

        elif (foundsurf == False):
            P0 = 0.
            P_a[i] = 0.
            Omega[i] = 0.

            # I) First Runge-Kutta step.
            rm = r0
            rho0_rk = rho0
            P0_rk = P0

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr1 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c3,c4,Rt)
            kp1 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # II) Second Runge-Kutta step.
            rm      = r0   + half * delta
            rho0_rk = rho0 + half * kr1
            P0_rk   = P0   + half * kp1

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr2 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c3,c4,Rt)
            kp2 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # III) Third Runge-Kutta step.
            rho0_rk = rho0 + half * kr2
            P0_rk   = P0 + half * kp2

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr3 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c3,c4,Rt)
            kp3 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # IV) Fourth Runge-Kutta step.
            rm      = r0 + delta
            rho0_rk = rho0 + kr3
            P0_rk   = P0 + kp3

            rho = rho_value(rm, Rt, c2, c3,c4)
            kr4 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c3,c4,Rt)
            kp4 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # Advance variables to next grid point.
            rho0_a[i] = rho0 + (kr1 + 2. * (kr2 + kr3) + kr4) / 6.

            # Advance Extra arrays
            m_a[i]  = m_function(r_a[i],Rt,c2,c3,c4)
            A_a[i]  = A_function(rm, m_a[i])
            rho_a[i] = rho_value(r_a[i],Rt,c2,c3,c4)
            
            e_a[i] = e_function(rho_a[i], rho0_a[i])

            # Tanto si se anula P como no, se vale esta ecuacion para la vs a primer orden:
            # fluid_vs[i] = np.sqrt(abs((P_a[i-1]-P_a[i])/(rho_a[i-1]-rho_a[i])))
           
               

            # Encontrando el final, el exterior de la estrella.
            # Recordar que fluid_atmos no está incluido acá (como en Ollin), y que no hay polvo en el exterior.
            if (rho0_a[i] <= fluid_atmos or rho0_a[i] > rho0_a[i - 1] or rho_a[i] <= fluid_atmos ) :
                # Set flag to true and save position
                # of last grid point inside star.
                foundsurf = True
                irad = i - 1

                # Find star radius using linear extrapolation from previous two points.
                TOV_rad = r_a[irad - 1] + dr * rho0_a[irad - 1] / (rho0_a[irad] - rho0_a[irad - 1])
                print("El radio extrapolado es:",TOV_rad) if debug == True else None
                print("El radio SIN extrapolar es:",r_a[i]) if debug == True else None


                # Set fluid density equal to zero.
                rho0_a[i] = 0.
                rho_a[i] = 0.
                e_a[i] = 0.
                
                

        # Sección 3: (Exterior):
        else:
            m_a[i]=m_function(r_a[i],Rt,c2,c3,c4)
            A_a[i] = A_function(r_a[i],m_a[i])
            P_a[i] = 0.
            rho0_a[i] = 0.
            rho_a[i] = 0.
            e_a[i] = 0.
            Omega[i] = 0.
            fluid_vs[i] = 0.

        """ 
        Exiten Cantidades fantasmas en OllinSphere
        Esto implica llenar espacios extra en los arreglos
        No voy a poner cantidades fantasmas acá.
        Esto SI se debe poner en fortran.
        rr[0] = rr[1]
        A_g[0] = A_g[1]
        P_g[0] = P_g[1]
        rho0_g[0] = rho0_g[1]
        rho_g[0] = rho_g[1]
        Omega_TOV2[0] = Omega_TOV2[1]
        fluid_vs[0] = fluid_vs[1]
        """



    ############################################################
    #### Cálculo de la Velocidad del Sonido a Segundo Orden ####
    ############################################################
    fluid_vs[0] = vs0

    for i in range(1,Nrtotal):

        if r_a[i]<Rt:
            delta_p2   = (P_a[i+1]   - P_a[i-1]  )
            delta_rho2 = (rho_a[i+1] - rho_a[i-1])
            
            fluid_vs[i] =np.sqrt(np.abs(delta_p2/delta_rho2))
        else:
            fluid_vs[i]=0.


    print("Saliendo de Función principal\n") if debug == True else None

    print("rp is:",rP)
    return (r_a, m_a, A_a, P_a, rho_a, rho0_a, Omega, fluid_vs,e_a, rad_P_null)






## Funcion principal2:
def principal_funtion2(Rt,c2,c3,c4,p0,e0,Nrtotal,dr):
    print("Entrando a función principal 2 !!!")

    # SURFACE PARAMETERS
    # Initialize flag and surface position.
    # Hay dos hipersuperficies. 
    foundsurf = False     # Superficie en la que rho = 0
    found_P_null = False  # Superficie en la que p=0

    irad_r = 0      # Heredado de Ollin. Sirve para guardar donde es el punto i del radio de la estrella.   
    irad_p = 0      #                    Sirve para guardar donde es el punto i donde la presion se anula
    #Nrtotal = 1000
    imin = 1        # El código se adapta al Código de Ollinsphere.
                    # Entonces, el ciclo inicia en i=1. Ahí el paso es dr/2 
                    # En i=0 pongo los valores cuando r = 0, que en nuestro caso, 
                    # NO implica divergencias. (ver pdf)

    #dr = (Rt + Rt * 0.5) / Nrtotal    # Esto es solo para que paso sea tal que llegue más afuera del radio
                                      # de la estrella.
    half = 0.5   # Así se trabaja en fortran, asi decidi manejarlo acá


    ## Inicializar arreglos:
    r_a   = np.ones(Nrtotal)

    rho_a = np.ones(Nrtotal)
    e_a = np.ones(Nrtotal)
    m_a   = np.ones(Nrtotal)
    A_a   = np.ones(Nrtotal)

    P_a      = np.ones(Nrtotal)
    rho0_a   = np.ones(Nrtotal)
    
    Omega    = np.ones(Nrtotal)      ###### Omega = P / rho 0
    fluid_vs = np.ones(Nrtotal)

    ## Inicializar constantes en el centro
    rhoc  = rho_c(Rt,c2,c3,c4)

    rho0c = rhoc/(1. + e0)
    vs0   = np.sqrt(2.0*np.pi*(p0+rhoc)*(p0+rhoc/3.)/c2 ) 

    
    fluid_atmos = 1e-3*rho0c * 0.0   # Solo se utiliza para decidir cuando rho total es negativa. 
                                     # No hay atmosfera en este código!
    

    ## Valores en el centro: (i=0)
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
    # order Runge-Kutta.


    for i in range(imin, Nrtotal):

        if rho_a[i] == 0 and P_a[i] != 0:
            print("Waring. La presion se anula fuera del radio de la estrella")
            return
 
        if (i == 1):
            r0 = 0.                 # r0 es el paso anterior.

            delta = half * dr       # El primer paso es dr/2
            r_a[i] = delta

            # Variables a solucionar
            rho0 = rho0c
            P0 = p0
        
        else:
            delta = dr              # Despues se avanza normal
            r0 = r_a[i - 1]
            r_a[i] = dr + r0

            rho0 = rho0_a[i - 1]
            P0 = P_a[i - 1]
  
            if (P_a[i-1]<0): P_a[i-1], P_a[i], P0 = 0.,0.,0.,

        
        # We only solve the equations inside the star.
        # Sección 1: (Núcleo):
        if (found_P_null == False):
            # I) First Runge-Kutta step.
            rm = r0
            rho0_rk = rho0
            P0_rk = P0

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr1 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2, c3,c4,Rt)
            kp1 = delta * drp(rm, P0_rk, Rt, c2,c3, c4)


            # II) Second Runge-Kutta step.
            rm      = r0   + half * delta
            rho0_rk = rho0 + half * kr1
            P0_rk   = P0   + half * kp1

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr2 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2,c3, c4,Rt)
            kp2 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # III) Third Runge-Kutta step.

            rho0_rk = rho0 + half * kr2
            P0_rk   = P0   + half * kp2

            rho =  rho_value(rm,Rt,c2,c3,c4)
            kr3 =  delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2,c3, c4,Rt)
            kp3 =  delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # IV) Fourth Runge-Kutta step.

            rm = r0 + delta

            rho0_rk = rho0 + kr3
            P0_rk = P0 + kp3

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr4 = delta * drho0dr(rm, P0_rk, rho0_rk, rho, c2,c3, c4,Rt)
            kp4 = delta * drp(rm, P0_rk,Rt, c2, c3,c4)

            # Advance

            # Advance eho0 to next grid point.
            rho0_a[i] = rho0 + (kr1 + 2. * (kr2 + kr3) + kr4) / 6.
            Pi = P0 + (kp1 + 2. * (kp2 + kp3) + kp4) / 6.

            # Fill extra arrays.
            m_a[i] = m_function(r_a[i],Rt,c2,c3,c4)
            A_a[i] = A_function(r_a[i], m_a[i])
            rho_a[i] = rho_value(r_a[i],Rt,c2,c3,c4)
            
            e_a[i] = e_function(rho_a[i], rho0_a[i])
            
                

            if (P0 > 0. and r_a[i]<=Rt):
                P_a[i] = Pi
                Omega[i] = P_a[i] / rho0_a[i]
                if e_a[i]<0:
                    print(f"Carefull. The radius {r_a[i]} has negative Specific energy e") if debug else None
            else:
                P_a[i] = 0.
                Omega[i] = 0.
                print("The radial point where p=0 is:", r_a[i-1])

                # Set flag to true and save this position.
                found_P_null = True
                irad_p = i - 1

                # Find the position using linear extrapolation from previous two points.
                rad_P_null = r_a[irad_p - 1] + dr * P_a[irad_p - 1] / (P_a[irad_p] - P_a[irad_p - 1])
                print("Radio en que la presión se anula extrapolando:",rad_P_null)
                if r_a[i]>=Rt: # Este if es para que salte directamente a la parte donde está la sup.
                        foundsurf = True

                    

        # We only solve the equations inside the star.
        # Seccion 2. Polvo. Solo la densidad de energia. La presión es cero.
        # Si es correcto calcular así la densidad de energia en reposo rho0?

        elif (foundsurf == False):
            P0 = 0.
            P_a[i] = 0.
            Omega[i] = 0.

            # I) First Runge-Kutta step.
            rm = r0
            rho0_rk = rho0
            P0_rk = P0

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr1 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c3,c4,Rt)
            kp1 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # II) Second Runge-Kutta step.
            rm      = r0   + half * delta
            rho0_rk = rho0 + half * kr1
            P0_rk   = P0   + half * kp1

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr2 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c3,c4,Rt)
            kp2 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # III) Third Runge-Kutta step.
            rho0_rk = rho0 + half * kr2
            P0_rk   = P0 + half * kp2

            rho = rho_value(rm,Rt,c2,c3,c4)
            kr3 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c3,c4,Rt)
            kp3 = delta * drp(rm, P0_rk,Rt, c2, c3,c3,c4)

            # IV) Fourth Runge-Kutta step.
            rm      = r0 + delta
            rho0_rk = rho0 + kr3
            P0_rk   = P0 + kp3

            rho = rho_value(rm, Rt, c2,c3, c4)
            kr4 = delta * drho0dr(rm, P0_rk, rho0_rk,rho,c2,c3,c4,Rt)
            kp4 = delta * drp(rm, P0_rk,Rt, c2,c3, c4)

            # Advance variables to next grid point.
            rho0_a[i] = rho0 + (kr1 + 2. * (kr2 + kr3) + kr4) / 6.

            # Advance Extra arrays
            m_a[i]  = m_function(r_a[i],Rt,c2,c3,c4)
            A_a[i]  = A_function(rm, m_a[i])
            rho_a[i] = rho_value(r_a[i],Rt,c2,c3,c4)
            
            e_a[i] = e_function(rho_a[i], rho0_a[i])

            # Tanto si se anula P como no, se vale esta ecuacion para la vs a primer orden:
            # fluid_vs[i] = np.sqrt(abs((P_a[i-1]-P_a[i])/(rho_a[i-1]-rho_a[i])))
           
               

            # Encontrando el final, el exterior de la estrella.
            # Recordar que fluid_atmos no está incluido acá (como en Ollin), y que no hay polvo en el exterior.
            if (rho0_a[i] <= fluid_atmos or rho0_a[i] > rho0_a[i - 1] or rho_a[i] <= fluid_atmos ) :
                # Set flag to true and save position
                # of last grid point inside star.
                foundsurf = True
                irad = i - 1

                # Find star radius using linear extrapolation from previous two points.
                TOV_rad = r_a[irad - 1] + dr * rho0_a[irad - 1] / (rho0_a[irad] - rho0_a[irad - 1])
                print("El radio extrapolado es:",TOV_rad)
                print("El radio SIN extrapolar es:",r_a[i])


                # Set fluid density equal to zero.
                rho0_a[i] = 0.
                rho_a[i] = 0.
                
                

        # Sección 3: (Exterior):
        else:
            m_a[i]=m_function(r_a[i],Rt,c2,c3,c4)
            A_a[i] = A_function(r_a[i],m_a[i])
            P_a[i] = 0.
            rho0_a[i] = 0.
            rho_a[i] = 0.
            e_a[i] = 0.
            Omega[i] = 0.
            fluid_vs[i] = 0.

        """ 
        Exiten Cantidades fantasmas en OllinSphere
        Esto implica llenar espacios extra en los arreglos
        No voy a poner cantidades fantasmas acá.
        Esto SI se debe poner en fortran.
        rr[0] = rr[1]
        A_g[0] = A_g[1]
        P_g[0] = P_g[1]
        rho0_g[0] = rho0_g[1]
        rho_g[0] = rho_g[1]
        Omega_TOV2[0] = Omega_TOV2[1]
        fluid_vs[0] = fluid_vs[1]
        """



    ############################################################
    #### Cálculo de la Velocidad del Sonido a Segundo Orden ####
    ############################################################
    fluid_vs[0] = vs0



    for i in range(1,Nrtotal):
        ## 
        if i+1>=Nrtotal:
            print("\n\nCarefull!")
            print("No hay demasiados puntos para salir de la estrella!")
            print("Aumentar el numero de pasos! (Nrtotal)\n")

            #En este caso, se calcula la velocidad del sonido a primer orden!
            delta_p2   = (P_a[i-1]   - P_a[i]  )
            delta_rho2 = (rho_a[i-1] - rho_a[i])
            fluid_vs[i] =np.sqrt(np.abs(delta_p2/delta_rho2))

            break

        if r_a[i]<Rt:
            delta_p2   = (P_a[i+1]   - P_a[i-1]  )
            delta_rho2 = (rho_a[i+1] - rho_a[i-1])
            fluid_vs[i] =np.sqrt(np.abs(delta_p2/delta_rho2))

        else:   
            fluid_vs[i]=0.

    print("Saliendo de Función principal 2\n")

    return (r_a, m_a, A_a, P_a, rho_a, rho0_a, Omega, fluid_vs,e_a)



"""
#Test rápido:

Rt = 12 
c2 = 3.274549162877732e-06
c4 = 1.4174741629268078e-09
pc = 4.328e-05
rho0_as = 2.87e-4 

rho_cc = c2*Rt**2 + c4 *Rt**4
ec = rho_cc/rho0_as -1 

r,m,a,P,rho,rho0,Omega,vs,e,rp = principal_funtion(Rt,c2,c4,pc,ec)

print("PLOT!")
plt.plot(r,e,'.')
plt.grid()
plt.show()
""" 
