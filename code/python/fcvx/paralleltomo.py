import numpy as np
#from numba import jit
from scipy import sparse
import astra

def paralleltomo_astra(N, nA):
    """
    Input:
        N Scalar denoting the number of discretization intervals in
        each dimesion, such that the domain consists of N^2 cells.
        theta Vector containing the angles in degrees.

    Output:
        A Coefficient matrix with N^2 columns and nA*p rows,
        where nA is the number of angles, i.e., length(theta).
    """
    proj_geom = astra.create_proj_geom('parallel', 1.0, N, np.linspace(0, np.pi, nA, False))
    vol_geom  = astra.create_vol_geom(N, N)
    proj_id   = astra.create_projector('line', proj_geom, vol_geom)
    matrix_id = astra.projector.matrix(proj_id)

    A = astra.matrix.get(matrix_id)
    astra.projector.delete(proj_id)
    astra.matrix.delete(matrix_id)
    return A


#@jit(nopython=True)
def paralleltomo(N, theta):
    """
    
    PARALLELTOMO Creates a 2D tomography test problem using parallel beams
    This function creates a 2D tomography test problem with an N-times-N
    domain, using p parallel rays for each angle in the vector theta.
    
    Input: 
       N           Scalar denoting the number of discretization intervals in 
                   each dimesion, such that the domain consists of N^2 cells.
       theta       Vector containing the angles in degrees.
    
    Output:
       A           Coefficient matrix with N^2 columns and nA*p rows, 
                   where nA is the number of angles, i.e., length(theta).
   
    This function is a simplified translation of the matlab code and should 
    only be used for the current exercise sheet.
  
    See also: fanbeamtomo, seismictomo.

    Jakob Sauer Jürgensen, Maria Saxild-Hansen and Per Christian Hansen,
    October 1, 201r, DTU Compute.

    Reference: A. C. Kak and M. Slaney, Principles of Computerized 
    Tomographic Imaging, SIAM, Philadelphia, 2001.
    """
    # Scalar denoting the distance from the first ray to the last.
    d = np.sqrt(2)*N
    
    # Number of parallel rays for each angle.
    p = int(np.round(np.sqrt(2)*N))
    
    #Define the number of angles.
    nA = len(theta)

    # The starting values both the x and the y coordinates. 
    x0 = np.linspace(-d/2,d/2,p)
    y0 = np.zeros(p)
    
    # The intersection lines.
    x = (np.arange(-N/2,N/2+1))
    y = x

    # Initialize vectors that contains the row numbers, the column numbers and
    # the values for creating the matrix A effiecently.
    rows = np.zeros(2*N*nA*p)
    cols = rows.copy()
    vals = rows.copy()
    idxend = 0
    
    # Loop over the chosen angles.
    for i in range(nA):   
        # All the starting points for the current angle.
        x0theta = np.cos(np.deg2rad(theta[i]))*x0-np.sin(np.deg2rad(theta[i]))*y0
        y0theta = np.sin(np.deg2rad(theta[i]))*x0+np.cos(np.deg2rad(theta[i]))*y0
        
        # The direction vector for all the rays corresponding to the current angle.
        a = -np.sin(np.deg2rad(theta[i]))
        b =  np.cos(np.deg2rad(theta[i]))
  
        # Loop over the rays.
        for j in range(p):
            if b==0:
                yx = y0theta[j]
                ty=[-np.inf for i in range(len(y))]
            if a==0:
                tx=[-np.inf for i in range(len(x))]
                if b!=0:
                    yx = [-np.inf for i in range(len(x))]
                    
            else:
                tx = (x - x0theta[j])/(a)
                yx = b*tx + y0theta[j]

            # Use the parametrisation of line to get the x-coordinates of
            # intersections with y = k, i.e. y constant.
            if b!=0:
                ty = (y - y0theta[j])/b
            xy = a*ty + x0theta[j]
            
            
            # Collect the intersection times and coordinates. 
            t = list(tx)+list(ty)
            xxy = np.array(list(x)+list(xy))
            yxy = np.array(list(yx)+list(y))
            I = (np.argsort(np.array(t)))
            xxy = xxy[I]
            yxy = yxy[I]        
            
            # Skip the points outside the box.
            I = [True if (xxy[i] >= -N/2 and xxy[i] <= N/2 and yxy[i] >= -N/2 and yxy[i] <= N/2) else False for i in range(len(xxy))]
            xxy = xxy[I]
            yxy = yxy[I]
            
            # Skip double points.
            if len(xxy)>0 or len(yxy)>0:
                I = [True]+[False if (abs(np.diff(xxy))[i] <= 1e-10 and abs(np.diff(yxy))[i] <= 1e-10) else True for i in range(len(xxy)-1)]
                xxy = xxy[I]
                yxy = yxy[I]
       
            # Calculate the length within cell and determines the number of cells which is hit.
            d = np.sqrt(np.power(np.diff(xxy),2) + np.power(np.diff(yxy),2))
            numvals = np.size(d)
            
            # Store the values inside the box.
            if numvals > 0:
            
                # If the ray is on the boundary of the box in the top or to the
                # right the ray does not by definition lie with in a valid cell.
                if ((b == 0 and abs(y0theta[j] - N/2) < 1e-15) or
                     (a == 0 and abs(x0theta[j] - N/2) < 1e-15))==False:

                    # Calculates the midpoints of the line within the cells.
                    xm = 0.5*(xxy[:-1]+xxy[1:]) + N/2
                    ym = 0.5*(yxy[:-1]+yxy[1:]) + N/2

                    # Translate the midpoint coordinates to index.
                    col = (np.floor(xm)*N + (N - np.floor(ym)))-1
                  
                    # Create the indices to store the values to vector for
                    # later creation of A matrix.
                    idxstart = idxend
                    idxend = idxstart + numvals 
                    idx = np.arange(idxstart,idxend)
                    

                    # Store row numbers, column numbers and values. 
                   
                    rows[idx] = i*p + j
                    cols[idx] = col
                    vals[idx] = d
                 

    # Truncate excess zeros.
    rows = rows[:idxend].reshape(idxend)
    cols = cols[:idxend].reshape(idxend)
    vals = vals[:idxend].reshape(idxend)
   
    # Create sparse matrix A from the stored values.
    A = sparse.coo_matrix((vals,(rows,cols)),shape=(p*nA,N**2))

    return A