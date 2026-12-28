import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import random
import math
import imageio.v2 as imageio
from IPython.display import clear_output
import gc

# define system
def roessler(L, t, a=0.2, b=0.2, c=5.7):
    x,y,z = L[0],L[1],L[2]
    dxdt = -y - z
    dydt = x + a*y
    dzdt = b + z*(x - c)
    return [dxdt, dydt, dzdt]

# evenly space stuff on circle using sunflower arrangement
# from https://stackoverflow.com/questions/28567166/uniformly-distribute-x-points-inside-a-circle
def sunflower(n,epsilon,alpha=2):
    # n is number of points
    # epsilon is the scaling factor
    # alpha has to do with how to place boundary points
    b = np.round(alpha*np.sqrt(n)) # number of boundary points
    phi = (np.sqrt(5) + 1) / 2     # golden ratio
    x_coords = []
    y_coords = []
    for k in range(1,n+1):
        r = radius_calc(k,n,b)*epsilon
        theta = (2*np.pi*k)/phi**2
        x_coords.append(r*np.cos(theta))
        y_coords.append(r*np.sin(theta))
    return x_coords,y_coords

def radius_calc(k,n,b):
    if k>n-b:
        r = 1
    else:
        r = np.sqrt(k - 1/2)/np.sqrt(n-(b+1)/2)
    return r


def animate_cloud_mp4(output_path,tot_time,rot_speed,integrate_speed,dt=0.001,
                      fade=False,fps=30,dpi=160,aspect=(16,10),
                      xmin=-10,xmax=10,ymin=-10,ymax=10,zmin=-3,zmax=20,
                      rmin=3,rmax=9,thmin=(3*np.pi)/4,thmax=(7*np.pi)/4,n_points=100,epsilon=0.8,
                      cmap='viridis',point_size=6,line_color='grey',line_width=0.1,
                      transient=100):
    # output_path is the path of the mp4 file to write, e.g. 'roessler_cloud.mp4'
    # tot_time is the total time in seconds of the movie
    # fps is the frames per second, assuming default of 30
    # rot_speed is how many 360 turns to make per movie
    # integrate_speed is how much ODE time passes per frame
    # dt is the integration time step for the cloud, default = 0.001
    # fade is default False, but if a number it fades the cloud out over that many seconds before the end
    # dpi sets the resolution: the uncropped canvas is 8.5*dpi pixels square,
    #      and the video is cropped to a frame of exactly the given aspect ratio around the attractor
    # aspect is the (width, height) ratio of the video, default (16,10); e.g. (16,9) for widescreen
    # xmin,xmax / ymin,ymax / zmin,zmax are the plot limits of the 3d volume the attractor lives in,
    #      defaults -10,10 / -10,10 / -3,20
    # rmin,rmax,thmin,thmax set where (in polar coords in the z=0 plane) the ball of initial conditions is centred
    # n_points is the number of initial conditions, epsilon the radius of the ball they start in
    # cmap, point_size: colormap and size of the scatter points
    # line_color, line_width: style of the static attractor outline
    # transient: ODE time dropped from the start of the outline so only the attractor itself is drawn

    # time stuff
    nframes = int(round(tot_time * fps)) # seconds * fps
    tmax = integrate_speed * nframes
    t = np.arange(0,tmax,dt)

    # fade: per-frame opacity, 1 until the fade starts, then ramping down to 0
    alphas = np.ones(nframes)
    if fade != False:
        if fade >= tot_time:
            print('error: fade time should be less than the total time')
            return
        fade_start = int(round((tot_time - fade) * fps))
        alphas[fade_start:] = np.linspace(1,0,nframes-fade_start)

    ##### defining the cloud of initial conditions on the attractor
    r = random.random()*(rmax-rmin) + rmin
    theta = random.random()*(thmax-thmin) + thmin

    # now for things epsilon close to that
    initials = np.zeros((n_points,3))
    initials[:,0],initials[:,1] = sunflower(n_points,epsilon)
    initials[:,0] += r*np.cos(theta)
    initials[:,1] += r*np.sin(theta)
    dists = np.sqrt(initials[:,0]**2+initials[:,1]**2)
    #####

    print('initializing integration...\n')
    # static outline of the attractor
    L0 = [-5,-3,0]
    t_out = np.arange(0,1500,0.01)
    out = odeint(roessler, L0, t_out)
    out = out[t_out >= transient] # drop the path in from L0

    # cloud: cloud_out[time_index, xyz, point]
    cloud_out = np.zeros((len(t),3,n_points))
    for i in range(n_points):
        cloud_out[:,:,i] = odeint(roessler, initials[i,:], t)
    print('integration complete.\n')

    angles = np.linspace(0,rot_speed * 360,nframes)-180
    frame_step = int(len(t) / nframes) - 1 # minus one is to prevent it from going over

    # build the figure, axes, line and scatter ONCE; every frame below only updates them
    mask_dpi = 64
    fig = plt.figure(figsize=(8.5,8.5),dpi=mask_dpi)
    ax = plt.axes(projection='3d')
    line, = ax.plot3D(out[:,0],out[:,1],out[:,2],color=line_color,linewidth=line_width)
    # use your limits, but widen them if the outline or the cloud goes outside them
    allx = np.concatenate([out[:,0],cloud_out[:,0,:].ravel()])
    ally = np.concatenate([out[:,1],cloud_out[:,1,:].ravel()])
    allz = np.concatenate([out[:,2],cloud_out[:,2,:].ravel()])
    ax.set_xlim([min(xmin,allx.min()),max(xmax,allx.max())])
    ax.set_ylim([min(ymin,ally.min()),max(ymax,ally.max())])
    ax.set_zlim([min(zmin,allz.min()),max(zmax,allz.max())])
    ax.set_axis_off()

    # find a fixed crop box that fits the whole attractor at every rotation angle:
    # the view repeats every 360 degrees, so check one full turn in 1-degree steps
    # (or the whole rotation if it's less than one turn), at low dpi to keep it fast
    # (angles here match the movie's own: azim = -45 + angle - 180)
    print('finding crop box...\n')
    span = min(rot_speed * 360, 360)
    mask = None
    for a in np.linspace(0, span, max(2, int(span) + 1)):
        ax.view_init(elev=10, azim=-45+a-180)
        fig.canvas.draw()
        m = (np.asarray(fig.canvas.buffer_rgba())[...,:3] < 250).any(axis=2)
        mask = m if mask is None else (mask | m)
    h_small, w_small = mask.shape
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows[0] == 0 or cols[0] == 0 or rows[-1] == h_small-1 or cols[-1] == w_small-1:
        print('warning: the attractor runs off the edge of the figure itself; '
              'widen xmin/xmax, ymin/ymax, zmin/zmax to fit it\n')

    # the cloud scatter, added after the crop box so it doesn't affect it
    # (it lives on the attractor, so it stays inside the box anyway)
    scat = ax.scatter(cloud_out[0,0,:],cloud_out[0,1,:],cloud_out[0,2,:],
                      c=dists,cmap=cmap,s=point_size,depthshade=False,edgecolors='none')

    # switch the same figure to full resolution and scale the crop box up
    fig.set_dpi(dpi)
    fig.canvas.draw()
    H, W = np.asarray(fig.canvas.buffer_rgba()).shape[:2]
    scale = H / h_small
    pad = int(0.04 * H) # margin around the attractor
    r0, r1 = int(rows[0]*scale)-pad, int((rows[-1]+1)*scale)+pad
    c0, c1 = int(cols[0]*scale)-pad, int((cols[-1]+1)*scale)+pad

    # smallest frame of exactly the given aspect ratio, both sides multiples of 8, that holds the box:
    # the frame is (aw*m*n) x (ah*m*n), where m is the smallest step that keeps both sides multiples of 8
    # (16:10 -> 64n x 40n, so 1280x800 at n=20; 16:9 -> 128n x 72n, so 1920x1080 at n=15)
    g = math.gcd(aspect[0],aspect[1])
    aw, ah = aspect[0]//g, aspect[1]//g
    m = 1
    while (aw*m) % 8 or (ah*m) % 8:
        m += 1
    n = max(-(-(c1-c0)//(aw*m)), -(-(r1-r0)//(ah*m)), 1)
    w, h = aw*m*n, ah*m*n

    # centre the frame on the attractor; any part past the canvas edge stays white
    r0 = (r0+r1)//2 - h//2; r1 = r0 + h
    c0 = (c0+c1)//2 - w//2; c1 = c0 + w
    sr0, sr1 = max(r0,0), min(r1,H)   # the part of the frame that lies on the canvas
    sc0, sc1 = max(c0,0), min(c1,W)
    frame = np.full((h,w,3), 255, dtype=np.uint8)
    print('cropped frame size: '+str(w)+' x '+str(h)+'\n')

    # write frames: move the cloud to time step n, set opacity and view, redraw, append
    with imageio.get_writer(output_path,fps=fps,codec='libx264',quality=8,macro_block_size=8) as writer:
        for i in range(nframes):
            n = frame_step*i
            scat._offsets3d = (cloud_out[n,0,:],cloud_out[n,1,:],cloud_out[n,2,:])
            scat.set_alpha(alphas[i])
            line.set_alpha(alphas[i])
            ax.view_init(elev=10, azim=-45+angles[i])
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())
            frame[sr0-r0:sr1-r0, sc0-c0:sc1-c0] = img[sr0:sr1, sc0:sc1, :3]
            writer.append_data(frame)
            print('writing frame '+str(i+1)+'/'+str(nframes),end='\r')

    plt.close(fig)
    gc.collect() # free the figure right away before the next movie starts
    print('\ndone! saved to '+output_path)

# animate_cloud_mp4('roessler_cloud.mp4', tot_time=60, rot_speed=2, integrate_speed=0.02, fade=2, dpi=512)
# widescreen instead of 16:10:
# animate_cloud_mp4('roessler_cloud.mp4', tot_time=60, rot_speed=2, integrate_speed=0.02, fade=2, dpi=512, aspect=(16,9))
