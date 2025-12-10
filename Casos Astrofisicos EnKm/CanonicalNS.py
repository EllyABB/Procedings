import matplotlib.pyplot as plt
import numpy as np

from PrincipalFuntion import principal_funtion
labelsize_for_all=16

rho = 2.87e-4 ##GU km^-2
print("\nEnergy density GU [km^-2]= ",rho)

P = 4.328e-05
print("\nPressure GU [km^-2]= ",P)

rho0_astr = rho #km^-2
p0_astr = P #km^-2

Rt=12


def rhoc_f(c2,c4):
	return  c2 * Rt ** 2 + c4 * Rt ** 4

def vs_funtion(Pc,c2,c4):
	rhoc=rhoc_f(c2,c4)
	vs2=2*np.pi*(Pc+rhoc)*(Pc+rhoc/3)/c2
	return np.sqrt(abs(vs2))

def spEnergy(c2,c4):
	rhoc = rhoc_f(c2,c4)
	e = (rhoc/rho0_astr)-1
	return e

def rho_c(c2,c4):
	return  c2 * Rt ** 2 + c4 * Rt ** 4

def mass_array(ra,c2,c4):
	m=np.ones(len(ra))
	rhoc = rho_c(c2,c4)
	for i in range(len(ra)):
		if ra[i]<Rt:
			m[i] = 4.*np.pi * ra[i]**3 * ( (rhoc/3.) - (c2 * (ra[i]**2)/5.) - (c4 * (ra[i]**4)/7.) )
		else:
			m[i] = 4.*np.pi * Rt**3 * ( (rhoc/3.) - (c2 * (Rt**2)/5.) - (c4 * (Rt**4)/7.) )
	return m

def Compacticity(ra,c2,c4):
	return 2 * mass_array(ra, c2, c4) / ra


N = 500
Nrtotal = 1000       # Number of grid points\n",

c2_a = np.logspace(-11, 5, N, endpoint=True)/10
c4_a = np.logspace(-11, 5,N, endpoint=True)/10


cmap = plt.get_cmap('nipy_spectral')
colors = [cmap(i) for i in np.linspace(0, 1, N)]


ymax = Rt + Rt * 0.2
r_a  = np.linspace(0.001, ymax , Nrtotal)

values_c2 = []
values_c4 = []
for c2 in c2_a:
	for c4 in c4_a:
		comp = Compacticity(r_a,c2,c4)
		vel  = vs_funtion(p0_astr,c2,c4)

		e = spEnergy(c2,c4)

		if (np.max(comp) < 8./9.) and (vel < 1.) and (e > 0.):
			values_c2.append(c2)
			values_c4.append(c4)



c2_ar = np.array(values_c2)
c4_ar = np.array(values_c4)

velocity = vs_funtion(p0_astr,c2_ar,c4_ar)


plot_velocity = False
if plot_velocity==True:
	plt.figure(figsize=(8,6))

	plt.scatter(c2_ar, c4_ar, c=velocity, cmap='copper', alpha=0.7)

	# Add colorbar
	cbar = plt.colorbar()
	cbar.set_label('Sound Velocity',fontsize=labelsize_for_all)

	plt.grid()

	plt.xscale('log')
	plt.yscale('log')

	plt.xticks(fontsize=14)
	plt.yticks(fontsize=14)

	plt.xlabel("$c_2$",fontsize=labelsize_for_all)

	plt.ylabel("$c_4$",fontsize=labelsize_for_all)

	plt.savefig("C2C4_NS.pdf")
	plt.show()

plot_RP=False
if plot_RP==True:
	Z=np.ones(len(c2_ar))
	for i in range(len(c2_ar)):
		c2=c2_ar[i]
		c4=c4_ar[i]
		e0 = spEnergy(c2,c4)
		_, _, _, _, _, _, _, _,_,Rp=principal_funtion(Rt,c2,c4,p0_astr,e0)
		
		#print("\n\n\nc2=",c2,", c4=",c4,", Rp=",Rp)

		if Rp > 12:
			Rp=12
		Z[i]=Rp

	plt.figure(figsize=(8,6))
	plt.scatter(c2_ar, c4_ar, c=Z, cmap='copper', alpha=0.7)

	# Add colorbar
	cbar = plt.colorbar()
	cbar.set_label('Core Radius',fontsize=labelsize_for_all)

	plt.grid()
	plt.figsize=(15, 15)

	plt.xscale('log')
	plt.yscale('log')

	plt.xticks(fontsize=14)
	plt.yticks(fontsize=14)

	plt.xlabel("$c_2$",fontsize=labelsize_for_all)
	plt.ylabel("$c_4$",fontsize=labelsize_for_all)


	plt.savefig("C2C4_R.pdf")
	plt.show()


print("Entrando a escribir: \"values.txt\"")
for i in range(len(c2_ar)):
	c2=c2_ar[i]
	c4=c4_ar[i]
	e0 = spEnergy(c2,c4)
	_, _, _, _, _, _, _, _,_,Rp=principal_funtion(Rt,c2,c4,p0_astr,e0)

	if Rp>10 and Rp<12:
		dta = str(c2)+ " " + str(c4) + " " + str(Rp)
		with open('values.txt', 'a') as f:
			f.write("\n".join(['',dta]))
            


