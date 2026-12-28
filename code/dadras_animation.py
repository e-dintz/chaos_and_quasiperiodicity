import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import random
import math
import imageio.v2 as imageio
from IPython.display import clear_output
import gc

# define system
def dadras(L, t, a=3, b=2.7, c=1.7, d=2, e=9):
    x,y,z = L[0],L[1],L[2]
    dxdt = y - a*x + b*y*z
    dydt = c*y - x*z + z
    dzdt = d*x*y - e*z
    return [dxdt, dydt, dzdt]


def animate_rotate_mp4(output_path,tot_time,rot_speed,integrate_speed,dt=0.001,initial_constriction_factor=0.7,fade=False,fps=30,dpi=160,
                       xmin=-10,xmax=10,ymin=-10,ymax=10,zmin=-5,zmax=9,epsilon=0.01):
    # output_path is the path of the mp4 file to write, e.g. 'dadras.mp4'
    # tot_time is the total time in seconds of the movie
    # fps is the frames per second, assuming default of 30
    # rot speed is the speed at which you want to rotate the movie,
    #      precisely it's how many 360 turns to make per movie
    # integrate speed is the speed at which you want to integrate the equation
    # dt is the integration time steps, default = 0.001
    # initial_constriction_factor is how constrained you want the initial conditions within the 3d volume
    #      which the attractor lives in, default = 0.7
    # fade is default false but if true it starts fading the movie by however many seconds you input before the end
    # dpi sets the resolution: the uncropped canvas is 8.5*dpi pixels square,
    #      and the video is cropped to an exact 16:9 frame around the attractor
    # xmin,xmax / ymin,ymax / zmin,zmax are the plot limits of the 3d volume the attractor lives in,
    #      defaults -23,23 / -33,30 / -5,50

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

    # integration
    L0 = [random.random()*(xmax-xmin)*initial_constriction_factor-((xmax-xmin)*initial_constriction_factor)/2,\
          random.random()*(ymax-ymin)*initial_constriction_factor-((ymax-ymin)*initial_constriction_factor)/2,\
          random.random()*(zmax-zmin)*initial_constriction_factor-((zmax-zmin)*initial_constriction_factor)/2]
    L0_2=[L0[0]+random.random()*epsilon,\
          L0[1]+random.random()*epsilon,\
          L0[2]+random.random()*epsilon]
    L0_3=[L0[0]+random.random()*epsilon,\
          L0[1]+random.random()*epsilon,\
          L0[2]+random.random()*epsilon]
    print('initializing integration...\n')
    out = odeint(dadras, L0, t)
    out2 = odeint(dadras, L0_2, t)
    out3 = odeint(dadras, L0_3, t)
    print('integration complete.\n')

    angles = np.linspace(0,rot_speed * 360,nframes)
    frame_step = int(len(t) / nframes) - 1 # minus one is to prevent it from going over

    # build the figure, axes and line ONCE; every frame below only updates them
    mask_dpi = 64
    fig = plt.figure(figsize=(8.5,8.5),dpi=mask_dpi)
    ax = plt.axes(projection='3d')
    line,  = ax.plot3D(out[:,0] ,out[:,1] ,out[:,2] ,c='royalblue',linewidth=0.75)
    line2, = ax.plot3D(out2[:,0],out2[:,1],out2[:,2],c='goldenrod',linewidth=0.75)
    line3, = ax.plot3D(out3[:,0],out3[:,1],out3[:,2],c='darkorchid',linewidth=0.75)
    # use your limits, but widen them if this movie's trajectory goes outside them
    # (e.g. the path in from a far-out starting point), so nothing is drawn off the figure
    big_xmin = np.min([out[:,0].min(), out2[:,0].min(), out3[:,0].min()])
    big_xmax = np.min([out[:,0].max(), out2[:,0].max(), out3[:,0].max()])
    big_ymin = np.min([out[:,1].min(), out2[:,1].min(), out3[:,1].min()])
    big_ymax = np.min([out[:,1].max(), out2[:,1].max(), out3[:,1].max()])
    big_zmin = np.min([out[:,2].min(), out2[:,2].min(), out3[:,2].min()])
    big_zmax = np.min([out[:,2].max(), out2[:,2].max(), out3[:,2].max()])
    ax.set_xlim([min(xmin,big_xmin),max(xmax,big_xmax)])
    ax.set_ylim([min(ymin,big_ymin),max(ymax,big_ymax)])
    ax.set_zlim([min(zmin,big_zmin),max(zmax,big_zmax)])
    ax.set_axis_off()

    # find a fixed crop box that fits the whole attractor at every rotation angle:
    # the view repeats every 360 degrees, so check one full turn in 1-degree steps
    # (or the whole rotation if it's less than one turn), at low dpi to keep it fast
    print('finding crop box...\n')
    span = min(rot_speed * 360, 360)
    mask = None
    for a in np.linspace(0, span, max(2, int(span) + 1)):
        ax.view_init(elev=30, azim=-45+a)
        fig.canvas.draw()
        m = (np.asarray(fig.canvas.buffer_rgba())[...,:3] < 250).any(axis=2)
        mask = m if mask is None else (mask | m)
    h_small, w_small = mask.shape
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows[0] == 0 or cols[0] == 0 or rows[-1] == h_small-1 or cols[-1] == w_small-1:
        print('warning: the attractor runs off the edge of the figure itself; '
              'widen xmin/xmax, ymin/ymax, zmin/zmax to fit it\n')

    # switch the same figure to full resolution and scale the crop box up
    fig.set_dpi(dpi)
    fig.canvas.draw()
    H, W = np.asarray(fig.canvas.buffer_rgba()).shape[:2]
    scale = H / h_small
    pad = int(0.04 * H) # margin around the attractor
    r0, r1 = int(rows[0]*scale)-pad, int((rows[-1]+1)*scale)+pad
    c0, c1 = int(cols[0]*scale)-pad, int((cols[-1]+1)*scale)+pad

    # smallest exact 16:9 frame, both sides multiples of 8 (128n x 72n), that holds the box
    # (this step includes the standard sizes 1280x720 at n=10 and 1920x1080 at n=15)
    n = max(-(-(c1-c0)//128), -(-(r1-r0)//72), 1)
    w, h = 128*n, 72*n

    # centre the frame on the attractor; any part past the canvas edge stays white
    r0 = (r0+r1)//2 - h//2; r1 = r0 + h
    c0 = (c0+c1)//2 - w//2; c1 = c0 + w
    sr0, sr1 = max(r0,0), min(r1,H)   # the part of the frame that lies on the canvas
    sc0, sc1 = max(c0,0), min(c1,W)
    frame = np.full((h,w,3), 255, dtype=np.uint8)
    print('cropped frame size: '+str(w)+' x '+str(h)+'\n')

    # write frames: update the line's data, opacity and view, redraw, append
    with imageio.get_writer(output_path,fps=fps,codec='libx264',quality=8,macro_block_size=8) as writer:
        for i in range(nframes):
            n = frame_step*i
            line.set_data_3d(out[:n,0],out[:n,1],out[:n,2])
            line.set_alpha(alphas[i])
            line2.set_data_3d(out2[:n,0],out2[:n,1],out2[:n,2])
            line2.set_alpha(alphas[i])
            line3.set_data_3d(out3[:n,0],out3[:n,1],out3[:n,2])
            line3.set_alpha(alphas[i])
            ax.view_init(elev=30, azim=-45+angles[i])
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())
            frame[sr0-r0:sr1-r0, sc0-c0:sc1-c0] = img[sr0:sr1, sc0:sc1, :3]
            writer.append_data(frame)
            print('writing frame '+str(i+1)+'/'+str(nframes),end='\r')

    plt.close(fig)
    gc.collect() # free the figure right away before the next movie starts
    print('\ndone! saved to '+output_path)

# animate_rotate_mp4('dadras.mp4', tot_time=60, rot_speed=2, integrate_speed=0.02, fade=2,dpi=512)
# to change the volume, pass the limits in, e.g.:
# animate_rotate_mp4('dadras.mp4', tot_time=60, rot_speed=2, integrate_speed=0.02, fade=2,dpi=512, zmin=0, zmax=55)
