"""Conservative Cartesian-cell projection onto the laboratory AB depth axis."""
import numpy as np


def ab_bin_fractions(geometry, s_left, s_right, y, dy, edges):
    """Fraction of each (s,y) rectangle in each AB bin; z has zero X projection.

    Integrates the projection of a uniform rectangular cell analytically. This
    avoids duplicate/empty-bin spikes from assigning rotated cell centers to
    bins. The solver uses a nodal sphere mask, not sphere cut-cell volumes:
    fractions are normalized inside [A,B] for the intersected boundary cells.
    """
    if s_right <= s_left or dy <= 0:
        raise ValueError('positive cell widths required')
    y=np.asarray(y).reshape(-1)
    edges=np.asarray(edges)
    if edges.ndim!=1 or len(edges)<2 or np.any(np.diff(edges)<=0):
        raise ValueError('strictly increasing AB edges required')
    k=geometry.rotation[0,0]
    h=geometry.rotation[0,1]
    width_s=abs(k)*(s_right-s_left)
    width_y=abs(h)*dy
    center=geometry.source[0]+geometry.radius+k*(s_left+s_right)/2+h*y
    a,b=min(width_s,width_y),max(width_s,width_y)
    t=edges[None,:]-(center[:,None]-(a+b)/2)
    if b < 1e-15:
        cdf=(edges[None,:]>=center[:,None]).astype(float)
    elif a < 1e-14*b:
        cdf=np.clip(t/b,0,1)
    else:
        cdf=np.empty_like(t)
        lower=t<a
        upper=t>b
        middle=~(lower|upper)
        cdf[lower]=np.maximum(t[lower],0)**2/(2*a*b)
        cdf[middle]=(t[middle]-a/2)/b
        cdf[upper]=1-np.maximum(a+b-t[upper],0)**2/(2*a*b)
        cdf=np.clip(cdf,0,1)
    fractions=np.maximum(np.diff(cdf,axis=1),0)
    norm=fractions.sum(axis=1)
    # Outside nodes carry zero dose, so return zero fractions for those cells.
    return np.divide(fractions,norm[:,None],out=np.zeros_like(fractions),where=norm[:,None]>0)
