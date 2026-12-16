"""Plane strain. X=thickness, Y=width. Upper triangular viscous gradient."""
from pathlib import Path
import sys,json,time,hashlib,os
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'phase1'))
from batch import P,BASE as OLD,signature
def solve(job,output):
    nx=ny=job['n'];cap=job['dt'];p=job['id'];end=1.
    import ufl as u,basix.ufl,dolfinx
    from dolfinx import fem,mesh
    from dolfinx.fem.petsc import NonlinearProblem
    from mpi4py import MPI
    from film import E,CS,OM,NU,KT,KM,dose
    assert MPI.COMM_WORLD.size==1
    start=time.monotonic()
    P={p:[(.25,1.),(.5,1.),(.75,1.),(1.,1.)]}
    coeff=np.array(job['coef'])
    dom=mesh.create_unit_square(MPI.COMM_SELF,nx,ny,cell_type=mesh.CellType.quadrilateral)
    def el(k,d):return basix.ufl.element(k,'quadrilateral',d)
    V=fem.functionspace(dom,basix.ufl.mixed_element([el('Lagrange',i) for i in [2,2,1,1]]+[el('DG',1)]*4))
    z=fem.Function(V);old=fem.Function(V)
    ux,uy,c,eta,a,b,l,s=u.split(z)
    _,_,co,_,ao,bo,lo,so=u.split(old)
    vx,vy,h,q,va,vb,vl,vs=u.TestFunctions(V)
    X=u.SpatialCoordinate(dom)
    dx=u.Measure('dx',domain=dom,metadata={'quadrature_degree':8})
    def facets(test):return mesh.locate_entities_boundary(dom,1,test)
    top=facets(lambda x:np.isclose(x[0],1))
    tags=mesh.meshtags(dom,1,top,np.ones(len(top),dtype=np.int32))
    ds=u.Measure('ds',domain=dom,subdomain_data=tags,metadata={'quadrature_degree':8})(1)
    bcs=[]
    for i,edges in enumerate([facets(lambda x:np.isclose(x[0],0)),facets(lambda x:np.isclose(x[0],0)|np.isclose(x[1],0)|np.isclose(x[1],1))]):
        W,_=V.sub(i).collapse()
        bcs.append(fem.dirichletbc(fem.Function(W),fem.locate_dofs_topological((V.sub(i),W),1,edges),V.sub(i)))
    I=u.Identity(2);F=u.variable(I+u.grad(u.as_vector([ux,uy])))
    J=u.det(F);c=u.variable(c);js=1+OM*CS*c
    mu=1/(2*(1+NU));la=NU/((1+NU)*(1-2*NU))
    invV=u.as_matrix([[u.exp(-a),-s*u.exp(-a-b)],[0,u.exp(-b)]])
    G=F/js**(1/3);H=G*invV
    log0=u.ln(J/js);log1=log0-a-b-l
    zz=js**(-2/3)
    def energy(M,r,L):return mu/2*(u.inner(M,M)+r-3)-mu*L+la/2*L**2
    ratio=fem.Constant(dom,float(1/job["g"]-1));tau=fem.Constant(dom,float(job["de"]))
    psi=js*(energy(G,zz,log0)+ratio*energy(H,zz*u.exp(-2*l),log1))
    stress=u.diff(psi,F)
    sigma=E/1e6*stress*F.T/J
    mech=E/(KT*CS**2)*u.diff(psi,c)
    # Intermediate Mandel stress; spin chosen to keep Fv upper triangular.
    T=mu*(H.T*H-I)+la*log1*I
    tz=mu*(zz*u.exp(-2*l)-1)+la*log1
    tr=u.tr(T)+tz
    active=fem.Constant(dom,float(job["g"]<1))
    D=active*((1+NU)*T-NU*tr*I)/tau
    dl=active*((1+NU)*tz-NU*tr)/tau
    shear=D[0,0]*s+2*D[0,1]*u.exp(b)
    sigz=E/1e6*js/J*(mu*(zz-1)+la*log0+ratio*tz)
    dt=fem.Constant(dom,1.);flux=fem.Constant(dom,1.)
    weights=[fem.Constant(dom,0.) for i in range(4)]
    shape=1-sum(w*u.cos((i+1)*np.pi*X[1]) for i,w in enumerate(weights))
    asm=lambda expr:float(fem.assemble_scalar(fem.form(expr)))
    norm=fem.Constant(dom,asm(shape*ds))
    R=(u.inner(stress,u.grad(u.as_vector([vx,vy])))+(c-co)*h+
       dt*u.dot(u.inv(F).T*u.grad(eta),u.inv(F).T*u.grad(h))+
       (eta-KM/KT*c-mech)*q+(a-ao-dt*D[0,0])*va+(b-bo-dt*D[1,1])*vb+
       (l-lo-dt*dl)*vl+(s-so-dt*shear)*vs)*dx-dt*flux*shape/norm*h*ds
    prob=NonlinearProblem(R,z,bcs=bcs,petsc_options_prefix='film2_',
        petsc_options={'snes_type':'newtonls','snes_rtol':1e-10,'snes_atol':1e-12,'snes_max_it':35,
        'ksp_type':'preonly','pc_type':'lu','pc_factor_mat_solver_type':'mumps'})
    fac=-E/1e6*js/J
    eqy=fac*(mu*((G*G.T)[1,1]-1)+la*log0)
    eqz=fac*(mu*(zz-1)+la*log0)
    vybranch=fac*ratio*(mu*((H*H.T)[1,1]-1)+la*log1)
    vzbranch=fac*ratio*tz
    expr=fem.Expression(u.as_vector([X[0],X[1],c,-sigma[1,1],-sigz,sigma[0,1],J,s,eqy,eqz,vybranch,vzbranch,a,b,l]),np.array([[.5,.5]]))
    cells=np.arange(nx*ny,dtype=np.int32)
    mass=fem.form(c*dx);mean=fem.form(-sigma[1,1]*dx)
    audit=job['audit']
    checks=[]
    if audit:
        scale=KT*CS**2
        grad=u.inv(F).T*u.grad(eta)
        forms=[fem.form(v) for v in [(E*psi+0.5*KM*(CS*c)**2)*dx,
          scale*flux*shape/norm*eta*ds,scale*u.dot(grad,grad)*dx,
          E*js*ratio*(u.inner(T,D)+tz*dl)*dx,
          E**2*(stress[0,0]**2+stress[1,0]**2)*ds]]
        work=loss=balance=0.
        initial=float(fem.assemble_scalar(forms[0]))
    t=0.;err=0.;k=0;frames=[];times=[];means=[]
    for idx,(stop,j) in enumerate(P[p]):
        for w,vv in zip(weights,coeff[idx]):w.value=float(vv)
        norm.value=asm(shape*ds)
        flux.value=j;t0=t
        while t<stop-1e-12:
            step=min(cap,max(cap/16,.2*(t-t0)),stop-t)
            dt.value=step;old.x.array[:]=z.x.array;prob.solve()
            if prob.solver.getConvergedReason()<=0:raise RuntimeError('SNES')
            t=min(stop,t+step);k+=1
            m=float(fem.assemble_scalar(mass))
            if not np.isfinite(m) or abs(m-dose(t,P[p]))>1e-8:raise RuntimeError('mass')
            err=max(err,abs(m-dose(t,P[p])))
            if audit:
                energy_now,power,diff,visc,tr2=[float(fem.assemble_scalar(f)) for f in forms]
                work+=step*power;loss+=step*(diff+visc)
                defect=energy_now-initial-work+loss
                balance=max(balance,abs(defect))
                if not np.isfinite([energy_now,power,diff,visc,tr2]).all() or min(diff,visc)<-1e-7:raise RuntimeError('energy')
                checks.append([t,energy_now,work,loss,defect,diff,visc,np.sqrt(max(0,tr2))])
            if k%20==0:print('progress',t,flush=True)
        v=expr.eval(dom,cells).reshape(-1,15)
        v=v[np.lexsort((v[:,1],np.rint(v[:,0]*nx-.5)))].reshape(nx,ny,15)
        if not np.isfinite(v).all() or v[:,:,6].min()<=0:raise RuntimeError('fields')
        np.testing.assert_allclose(v[...,3:5],v[...,8:10]+v[...,10:12],rtol=1e-9,atol=1e-10)
        if job['g']==1:assert np.max(abs(v[...,[7,10,11,12,13,14]]))<1e-10
        frames.append(v);times.append(t);means.append(float(fem.assemble_scalar(mean)))
        print(p,t,k,means[-1],flush=True)
        if t>=end-1e-10:break
    output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output/'fields.npz',time=times,mean=means,fields=frames)
    info=dict(nx=nx,ny=ny,dt=cap,protocol=p,coefficients=coeff.tolist(),steps=k,seconds=time.monotonic()-start,
              mass_error=err,mean=means[-1],dolfinx=dolfinx.__version__)
    info['job']=job
    if audit:
        info.update(balance=balance/max(abs(work),1.e-20),traction_Pa=max(v[-1] for v in checks))
        np.savetxt(output/'energy.csv',checks,delimiter=',',header='t,energy,work,loss,defect,diff,visc,top_rms_Pa',comments='')
    print(info,flush=True)
    (output/'summary.json').write_text(json.dumps(info,indent=2))







