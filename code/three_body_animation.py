import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint, ODEintWarning
import random
import math
import imageio.v2 as imageio
from IPython.display import clear_output
import gc
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
import warnings

# define system
def three_bp(L,t):
    # state variables for the bodies
    x1x,x1y = L[0], L[1]
    x2x,x2y = L[2], L[3]
    x3x,x3y = L[4], L[5]

    # first derivatives
    dx1x_dt,dx1y_dt = L[6] , L[7]
    dx2x_dt,dx2y_dt = L[8] , L[9]
    dx3x_dt,dx3y_dt = L[10], L[11]

    # distances
    x1_x2 = np.sqrt((x1x-x2x)**2 + (x1y-x2y)**2)
    x1_x3 = np.sqrt((x1x-x3x)**2 + (x1y-x3y)**2)
    x2_x3 = np.sqrt((x2x-x3x)**2 + (x2y-x3y)**2)

    # their second derivatives
    ddx1x_dtt   = -(x1x-x2x)/(x1_x2**3) - (x1x-x3x)/(x1_x3**3)
    ddx1y_dtt   = -(x1y-x2y)/(x1_x2**3) - (x1y-x3y)/(x1_x3**3)
    ddx2x_dtt   = -(x2x-x1x)/(x1_x2**3) - (x2x-x3x)/(x2_x3**3)
    ddx2y_dtt   = -(x2y-x1y)/(x1_x2**3) - (x2y-x3y)/(x2_x3**3)
    ddx3x_dtt   = -(x3x-x1x)/(x1_x3**3) - (x3x-x2x)/(x2_x3**3)
    ddx3y_dtt   = -(x3y-x1y)/(x1_x3**3) - (x3y-x2y)/(x2_x3**3)

    return [dx1x_dt,dx1y_dt,
            dx2x_dt,dx2y_dt,
            dx3x_dt,dx3y_dt,
            ddx1x_dtt,ddx1y_dtt,
            ddx2x_dtt,ddx2y_dtt,
            ddx3x_dtt,ddx3y_dtt]


def animate_three_body_mp4(output_path,tot_time,integrate_speed=0.1,dt=0.001,initial_constriction_factor=0.7,
                           bounds=(-2,2,-2,2),tail_length=30,fade_frac=0.25,fade=False,
                           colors=('k','cornflowerblue','maroon'),max_attempts=20,min_sep=None,
                           reject_ejections=True,eject_dist=None,eject_frac=0.2,fps=30,size=(1280,800)):
    # output_path is the path of the mp4 file to write, e.g. 'three_body.mp4'
    # tot_time is the total time in seconds of the movie
    # integrate_speed is how much simulation time passes per movie frame (your old frame_dt), default = 0.1
    # dt is the integration time step, default = 0.001
    # initial_constriction_factor is how constrained the starting positions are within bounds, default = 0.7
    # bounds = (xmin,xmax,ymin,ymax) is the box the starting positions are drawn from
    # tail_length is how many frames of trail each body leaves behind
    # fade_frac is the fraction of the tail (at its old end) that fades out
    # fade is default false but if true it starts fading the movie by however many seconds you input before the end
    # colors are the three body colors
    # max_attempts is how many sets of initial conditions to try before giving up
    #      (a failed integration usually means two bodies collided)
    # min_sep is optional: if set, also reject runs where any two bodies get closer than this,
    #      which catches near-collisions that integrate fine but fling a body off to infinity
    # reject_ejections, default True, also rejects runs where a body gets ejected: a body counts as ejected
    #      if it is farther than eject_dist from BOTH other bodies for more than eject_frac of the simulation
    # eject_dist defaults to 2x the larger side of bounds (8 for the default -2..2 box)
    # eject_frac is the fraction of the simulation a body may spend that far out, default = 0.2
    # size = (width, height) is the exact video size in pixels, default (1280,800);
    #      both must be multiples of 8 so the video isn't rescaled. The aspect ratio follows from it,
    #      e.g. (1920,1080) for 16:9. Dots and lines are scaled so they look the same relative to
    #      the frame height as they did on the old 8.5 inch square figure

    # size check
    W, H = int(size[0]), int(size[1])
    if W % 8 or H % 8:
        print('error: both sides of size should be multiples of 8, e.g. (1280,800) or (1920,1080)')
        return

    # time stuff
    nframes = int(round(tot_time * fps)) # seconds * fps
    frame_step = int(round(integrate_speed / dt)) # solver steps per frame
    if frame_step < 1:
        print('error: integrate_speed should be at least dt')
        return
    t = np.arange(nframes * frame_step + 1) * dt # exactly enough steps for every frame

    # fade: per-frame opacity, 1 until the fade starts, then ramping down to 0
    alphas = np.ones(nframes)
    if fade != False:
        if fade >= tot_time:
            print('error: fade time should be less than the total time')
            return
        fade_start = int(round((tot_time - fade) * fps))
        alphas[fade_start:] = np.linspace(1,0,nframes-fade_start)

    # tail: one alpha per solver step, newest first
    n_fade = int(tail_length * fade_frac)
    tail_alphas = np.concatenate([np.ones(tail_length-n_fade), np.linspace(1,0,n_fade)])
    seg_alphas = np.repeat(tail_alphas, frame_step)

    # integration, retrying with new initial conditions if it fails
    xmin,xmax,ymin,ymax = bounds
    def rand_in(lo,hi):
        return (lo+hi)/2 + (random.random()-0.5)*(hi-lo)*initial_constriction_factor

    out = None
    for attempt in range(1, max_attempts+1):
        L0 = [rand_in(xmin,xmax), rand_in(ymin,ymax),
              rand_in(xmin,xmax), rand_in(ymin,ymax),
              rand_in(xmin,xmax), rand_in(ymin,ymax),
              0,0,0,0,0,0]
        print('initializing integration (attempt '+str(attempt)+'/'+str(max_attempts)+')...')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ODEintWarning) # we check the result ourselves below
            sol, info = odeint(three_bp, L0, t, full_output=True)

        if info['message'] != 'Integration successful.' or not np.all(np.isfinite(sol)):
            print('  integration failed ('+info['message'].strip()+'), probably a collision; retrying\n')
            continue
        # pairwise distances over time: d[k,a,b] = distance between bodies a and b at step k
        pos = sol[:,0:6].reshape(-1,3,2)
        d = np.linalg.norm(pos[:,:,None,:]-pos[:,None,:,:],axis=3)

        if min_sep is not None:
            closest = d[:,[0,0,1],[1,2,2]].min()
            if closest < min_sep:
                print('  bodies came within '+format(closest,'.3g')+' of each other; retrying\n')
                continue

        if reject_ejections:
            far = eject_dist if eject_dist is not None else 2*max(xmax-xmin, ymax-ymin)
            others = [(1,2),(0,2),(0,1)]
            # for each body, the fraction of steps it spends far from both other bodies
            far_frac = [np.mean((d[:,b,o1] > far) & (d[:,b,o2] > far)) for b,(o1,o2) in enumerate(others)]
            worst = int(np.argmax(far_frac))
            if far_frac[worst] > eject_frac:
                print('  body '+str(worst)+' ('+str(colors[worst])+') was ejected: farther than '+format(far,'.3g')+
                      ' from the others for '+format(100*far_frac[worst],'.0f')+'% of the run; retrying\n')
                continue
        out = sol
        print('integration complete.\n')
        break

    if out is None:
        print('error: no collision-free run found in '+str(max_attempts)+' attempts; '
              'try a smaller tot_time or integrate_speed, or more attempts')
        return

    # build the figure ONCE at exactly W x H pixels: the figure is 8.5 inches tall (as before),
    # so dpi = H/8.5 keeps dots and lines the same size relative to the frame height
    dpi = H / 8.5
    fig = plt.figure(figsize=(W/dpi, H/dpi), dpi=dpi)
    ax = fig.add_axes([0,0,1,1]) # axes fill the figure, so every frame is the same size
    ax.set_axis_off()
    tails = [ax.add_collection(LineCollection([])) for c in colors]
    dot_rgba = np.array([to_rgba(c) for c in colors])
    dots = ax.scatter([0,0,0],[0,0,0],c=dot_rgba,s=80,zorder=3)

    # write frames: update tails, dots, limits and opacity, redraw, append
    with imageio.get_writer(output_path,fps=fps,codec='libx264',quality=8,macro_block_size=8) as writer:
        for i in range(nframes):
            n = (i+1) * frame_step # current solver step
            lower = max(0, n - tail_length*frame_step)
            for b in range(3): # bodies
                pts = out[lower:n+1, 2*b:2*b+2]
                segs = np.stack([pts[:-1],pts[1:]],axis=1)
                rgba = np.tile(to_rgba(colors[b]),(len(segs),1))
                rgba[:,3] = seg_alphas[:len(segs)][::-1] * alphas[i] # oldest segment first
                tails[b].set_segments(segs)
                tails[b].set_color(rgba)
            dots.set_offsets(out[n,0:6].reshape(3,2))
            dot_rgba[:,3] = alphas[i]
            dots.set_facecolor(dot_rgba)
            dots.set_edgecolor(dot_rgba)

            # limits follow everything the bodies have covered so far
            fxmin,fxmax = out[:n+1,0:6:2].min(), out[:n+1,0:6:2].max()
            fymin,fymax = out[:n+1,1:6:2].min(), out[:n+1,1:6:2].max()
            x_dist,y_dist = max(fxmax-fxmin,1e-9), max(fymax-fymin,1e-9)
            ax.set_xlim(fxmin-0.1*x_dist, fxmax+0.1*x_dist)
            ax.set_ylim(fymin-0.1*y_dist, fymax+0.1*y_dist)

            fig.canvas.draw()
            writer.append_data(np.asarray(fig.canvas.buffer_rgba())[:H,:W,:3])
            print('writing frame '+str(i+1)+'/'+str(nframes),end='\r')

    plt.close(fig)
    gc.collect() # free the figure right away before the next movie starts
    print('\ndone! saved to '+output_path)

# animate_three_body_mp4('three_body.mp4', tot_time=60, fade=2)
# 16:9 at 1080p instead:
# animate_three_body_mp4('three_body.mp4', tot_time=60, fade=2, size=(1920,1080))
