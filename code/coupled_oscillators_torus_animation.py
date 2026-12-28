import matplotlib.pyplot as plt
import numpy as np
import math
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d import proj3d
from matplotlib.colors import to_rgba
from scipy.integrate import odeint
import random
import imageio.v2 as imageio
import gc

def generate_tangent_circle(centroid,radius,n):
    # this one is to make the circles that are tagent to the x-y plane
    # they face radially outward from the origin
    # centered at the centroid
    # radius is the radius of the circle
    # n is number of points to sample


    # if the z-coordinate isn't zero then this won't work
    if centroid[2]!=0:
        print('z-coord must be zero')
    else:
        # compute angle from origin
        # from https://stackoverflow.com/questions/12038674/x-y-direction-to-degree
        angle = math.atan2(centroid[1],centroid[0]) # in radians
        # print(angle/np.pi * 180)

        # put unit circle on origin and then multiply by radius
        unit_circ = np.zeros((3,n+1))
        unit_circ[0,:] = np.cos(np.linspace(0,2*np.pi ,n+1))
        unit_circ[1,:] = np.sin(np.linspace(0,2*np.pi,n+1))
        origin_circ = radius*unit_circ

        # rotate 90º about y-axis
        y90_rot =np.array([[np.cos(np.pi/2) ,    0     ,np.sin(np.pi/2) ],
                           [0               ,    1     ,       0        ],
                           [-np.sin(np.pi/2),    0     , np.cos(np.pi/2)]])
        origin_circ_perp = y90_rot@origin_circ

        # rotate the correct angle about z-axis
        angle  +=np.pi/2
        z_rot   =np.array([[np.cos(angle),-np.sin(angle),  0  ],
                           [np.sin(angle), np.cos(angle),  0  ],
                           [     0       ,      0       ,  1  ]])
        origin_circ_oriented = z_rot@origin_circ_perp

        # now translate it to the correct spot
        final_circ = np.zeros((3,n+1))
        final_circ[0,:] = centroid[0] + origin_circ_oriented[0,:]
        final_circ[1,:] = centroid[1] + origin_circ_oriented[1,:]
        final_circ[2,:] = origin_circ_oriented[2,:]
        return final_circ.T

def generate_theta1_lines(r1, r2, n1, n2=30):
    # r1: radius from origin
    # r2: thickness of torus
    # n1: number of circles to generate
    # n2: number of points to sample in each circle
    centroids = np.zeros((n1,3))
    centroids[:,0] = r1*np.cos(np.linspace(0,2*np.pi ,n1))
    centroids[:,1] = r1*np.sin(np.linspace(0,2*np.pi ,n1))


    circles_out = np.zeros((n1,n2+1,3))
    for i in range(n1):
        centroid = centroids[i]
        circle_i = generate_tangent_circle(centroid,r2,n2)
        circles_out[i,:,:] = circle_i

    return circles_out

def generate_theta2_lines(r1, r2, n1, n2=90):
    # r1: radius from origin
    # r2: thickness of torus
    # n1: number of circles to generate
    # n2: sampling rate for circles
    radii = r1+r2*np.cos(np.linspace(0,2*np.pi,n1))
    heights = r2*np.sin(np.linspace(0,2*np.pi,n1))
    circles_out = np.zeros((n1,n2+1,3))
    for i in range(n1):
        circle_i = np.zeros((n2+1,3))
        circle_i[:,0] = radii[i]*np.cos(np.linspace(0,2*np.pi,n2+1))
        circle_i[:,1] = radii[i]*np.sin(np.linspace(0,2*np.pi,n2+1))
        circle_i[:,2] = heights[i]*np.ones(n2+1)
        circles_out[i,:,:] = circle_i
    return circles_out

def generate_torus_lines(r1,r2,n1,n2,width_sample=30,length_sample=90):
    out1 = generate_theta1_lines(r1,r2,n1,n2=width_sample)
    out2 = generate_theta2_lines(r1,r2,n2,n2=length_sample)
    return [out1, out2]


def coupled_oscillator(L,t,w1,w2,K1,K2):
    th1 = L[0]
    th2 = L[1]
    dth1_dt = w1 + K1*np.sin(th2-th1)
    dth2_dt = w2 + K2*np.sin(th1-th2)
    return [dth1_dt, dth2_dt]

def thetas_to_cartesian(theta1,theta2,r1,r2):
    # mathematics from https://math.stackexchange.com/questions/358825/parametrisation-of-the-surface-a-torus
    # theta1,theta2 are from the dynamical system
    # r1: radius from origin
    # r2: thickness of torus
    x = (r2*np.cos(theta1)+r1)*np.cos(theta2)
    y = (r2*np.cos(theta1)+r1)*np.sin(theta2)
    z =  r2*np.sin(theta1)
    return np.array([x,y,z]).T


def animate_torus_mp4(output_path,tot_time,rot_speed,integrate_speed=0.05,dt=0.01,
                      w1=None,w2=None,K1=None,K2=None,L0=None,
                      n_slips=(2,6),w_ratio=(1.5,4),
                      torus_radius=5,torus_thickness=2,n_rings=30,n_latitudes=30,
                      tail_length=60,fade_frac=0.25,fade=False,
                      cmap='plasma',line_width=1,mesh_color='k',mesh_width=0.3,
                      depth_lift=0.1,elev=30,azim=60,fps=30,dpi=160,aspect=(16,9),marker_size=20):
    # output_path is the path of the mp4 file to write, e.g. 'torus.mp4'
    # tot_time is the total time in seconds of the movie
    # rot_speed is how many 360 turns to make per movie
    # integrate_speed is how much ODE time passes per movie frame, default = 0.05
    # dt is the integration time step, default = 0.01
    # w1,w2 are the natural frequencies and K1,K2 the coupling strengths of the oscillators
    # L0 = [theta1, theta2] is the initial point
    #      any of w1,w2,K1,K2,L0 left as None is chosen at random:
    #      L0 uniformly on the torus; the slower frequency uniformly in 0.3..0.8 and the faster one
    #      w_ratio times that (either one can be the fast one); and the total coupling K1+K2 set so the
    #      movie shows a random number of phase slips in the n_slips range (see below)
    #      the chosen values are printed so a run can be repeated
    # n_slips = (low, high) is the range for how many phase slips the movie shows, default (2,6), or one number:
    #      the phase difference phi = theta2 - theta1 obeys dphi/dt = (w2-w1) - (K1+K2)*sin(phi), which locks
    #      if K1+K2 > |w2-w1|. just below that it nearly locks, tracing a loop over and over, then slips
    #      across the torus to a new loop, every 2pi/sqrt((w2-w1)^2-(K1+K2)^2) of ODE time
    # w_ratio = (low, high) is the range for how many times faster one oscillator is than the other, default (1.5,4)
    # torus_radius, torus_thickness are r1, r2 of the torus
    # n_rings, n_latitudes are how many mesh circles to draw each way around the torus
    # tail_length is how many frames of trail the line leaves behind
    # fade_frac is the fraction of the tail (at its old end) that fades out
    # fade is default false but if a number it fades the movie out over that many seconds before the end
    # cmap colours the line by time: each piece keeps the colour of when it was drawn,
    #      from the start of the movie (dark) to the end (bright) for plasma
    # line_width is the width of the trajectory, mesh_color and mesh_width style the torus mesh
    # depth_lift: the mesh and line are drawn far to near so nearer things cover farther ones; for that sorting
    #      only, the line counts as sitting depth_lift*torus_thickness above the surface, so where it crosses
    #      a mesh line on the side facing you it's drawn on top, and on the far side underneath.
    #      it's still drawn exactly on the torus. default = 0.1; 0 sorts it as lying right on the surface
    # elev, azim set the starting camera angle; the camera then turns rot_speed times about the z axis
    # dpi sets the resolution: the uncropped canvas is 8.5*dpi pixels square,
    #      and the video is cropped to a frame of exactly the given aspect ratio around the torus
    # aspect is the (width, height) ratio of the video, default (16,9)
    # marker_size is the size of the black marker at the head of the trajectory, default = 20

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

    ##### pick anything not given at random
    if L0 is None:
        L0 = [random.random()*2*np.pi,random.random()*2*np.pi]

    # frequencies: one is w_ratio times the other
    ratio = random.uniform(*w_ratio)
    if w1 is None and w2 is None:
        slow = random.uniform(0.3,0.8)
        w1, w2 = (slow*ratio, slow) if random.random() < 0.5 else (slow, slow*ratio)
    elif w1 is None:
        w1 = w2*ratio if random.random() < 0.5 else w2/ratio
    elif w2 is None:
        w2 = w1*ratio if random.random() < 0.5 else w1/ratio

    # coupling: K = K1+K2 just below the gap |w2-w1|, so the movie shows the chosen number of slips:
    # slips in the movie = t[-1]*sqrt(gap^2 - K^2)/(2pi), so K = sqrt(gap^2 - (2pi*slips/t[-1])^2)
    gap = abs(w2 - w1)
    if K1 is None or K2 is None:
        slips = random.uniform(*n_slips) if np.ndim(n_slips) else n_slips
        slip_rate = 2*np.pi*slips/t[-1]
        if slip_rate >= gap:
            K = 0.0 # the frequencies are too close to slip that often even with no coupling
        else:
            K = np.sqrt(gap**2 - slip_rate**2)
        # split K between the two, keeping any one you gave
        if K1 is None and K2 is None:
            frac = random.uniform(0.2,0.8)
            K1, K2 = frac*K, (1-frac)*K
        elif K1 is None:
            K1 = max(K - K2, 0)
        else:
            K2 = max(K - K1, 0)

    # report what this run will do
    K = K1 + K2
    if K >= gap:
        behaviour = 'phase-locks (steady state)'
    else:
        behaviour = format(t[-1]*np.sqrt(gap**2 - K**2)/(2*np.pi),'.2g')+' phase slips in the movie'
    print('parameters: w1='+format(w1,'.4g')+', w2='+format(w2,'.4g')+', K1='+format(K1,'.4g')+', K2='+format(K2,'.4g')
          +', L0=['+format(L0[0],'.4g')+', '+format(L0[1],'.4g')+'] -> '+behaviour+'\n')
    #####

    # integration
    print('initializing integration...\n')
    out = odeint(coupled_oscillator,L0,t,args=(w1,w2,K1,K2,))
    print('integration complete.\n')
    theta1, theta2 = np.mod(out[:,0],2*np.pi),np.mod(out[:,1],2*np.pi)
    theta_cartesian = thetas_to_cartesian(theta1,theta2,r1=torus_radius,r2=torus_thickness)
    segs = np.stack([theta_cartesian[:-1], theta_cartesian[1:]], axis=1)  # one segment between each pair of points
    seg_colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(segs)))        # colour by time over the whole run
    # outward surface normal at each segment, used only for depth sorting (see depth_lift)
    seg_normals = np.array([np.cos(theta1)*np.cos(theta2), np.cos(theta1)*np.sin(theta2), np.sin(theta1)]).T[:-1]

    angles = np.linspace(0,rot_speed * 360,nframes)

    # build the figure, axes, mesh and line ONCE; every frame below only updates them
    out1, out2 = generate_torus_lines(r1=torus_radius,r2=torus_thickness,
                                      n1=n_rings     ,n2=n_latitudes)
    mask_dpi = 64
    fig = plt.figure(figsize=(8.5,8.5),dpi=mask_dpi)
    ax = fig.add_subplot(projection='3d')
    # the mesh and the trajectory are drawn as ONE collection of short segments, re-sorted far to near
    # every frame, so whatever is closer to the camera is drawn on top (matplotlib doesn't do this
    # itself: it draws each collection's segments in the order given)
    mesh_segs = np.concatenate([np.stack([c[:-1],c[1:]],axis=1) for c in [*out1,*out2]])
    mesh_rgba = np.tile(to_rgba(mesh_color),(len(mesh_segs),1))
    mesh_lw = np.full(len(mesh_segs), mesh_width)
    scene = ax.add_collection3d(Line3DCollection(mesh_segs, colors=mesh_rgba, linewidth=mesh_width))
    m = np.max([np.max(np.abs(out1)),np.max(np.abs(out2))])
    ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_zlim(-m, m)
    ax.set_axis_off()

    # find a fixed crop box that fits the whole torus at every rotation angle:
    # the view repeats every 360 degrees, so check one full turn in 1-degree steps
    # (or the whole rotation if it's less than one turn), at low dpi to keep it fast
    # (the line lives on the torus, so the mesh alone sets the box)
    print('finding crop box...\n')
    span = min(rot_speed * 360, 360)
    mask = None
    for a in np.linspace(0, span, max(2, int(span) + 1)):
        ax.view_init(elev=elev, azim=azim+a)
        fig.canvas.draw()
        mask_a = (np.asarray(fig.canvas.buffer_rgba())[...,:3] < 250).any(axis=2)
        mask = mask_a if mask is None else (mask | mask_a)
    h_small, w_small = mask.shape
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows[0] == 0 or cols[0] == 0 or rows[-1] == h_small-1 or cols[-1] == w_small-1:
        print('warning: the torus runs off the edge of the figure itself\n')

    # black marker at the head of the trajectory, drawn on top of everything
    ax.computed_zorder = False
    head = ax.scatter([theta_cartesian[0,0]],[theta_cartesian[0,1]],[theta_cartesian[0,2]],
                      color='k',s=marker_size,depthshade=False,zorder=3)

    # switch the same figure to full resolution and scale the crop box up
    fig.set_dpi(dpi)
    fig.canvas.draw()
    H, W = np.asarray(fig.canvas.buffer_rgba()).shape[:2]
    scale = H / h_small
    pad = int(0.04 * H) # margin around the torus
    r0, r1 = int(rows[0]*scale)-pad, int((rows[-1]+1)*scale)+pad
    c0, c1 = int(cols[0]*scale)-pad, int((cols[-1]+1)*scale)+pad

    # smallest frame of exactly the given aspect ratio, both sides multiples of 8, that holds the box:
    # the frame is (aw*step*n) x (ah*step*n), where step is the smallest that keeps both sides multiples of 8
    # (16:9 -> 128n x 72n, so 1280x720 at n=10 and 1920x1080 at n=15)
    g = math.gcd(aspect[0],aspect[1])
    aw, ah = aspect[0]//g, aspect[1]//g
    step = 1
    while (aw*step) % 8 or (ah*step) % 8:
        step += 1
    n = max(-(-(c1-c0)//(aw*step)), -(-(r1-r0)//(ah*step)), 1)
    w, h = aw*step*n, ah*step*n

    # centre the frame on the torus; any part past the canvas edge stays white
    r0 = (r0+r1)//2 - h//2; r1 = r0 + h
    c0 = (c0+c1)//2 - w//2; c1 = c0 + w
    sr0, sr1 = max(r0,0), min(r1,H)   # the part of the frame that lies on the canvas
    sc0, sc1 = max(c0,0), min(c1,W)
    frame = np.full((h,w,3), 255, dtype=np.uint8)
    print('cropped frame size: '+str(w)+' x '+str(h)+'\n')

    # write frames: update the tail, opacity and view, sort everything far to near, redraw, append
    with imageio.get_writer(output_path,fps=fps,codec='libx264',quality=5,macro_block_size=8) as writer:
        for i in range(nframes):
            n = (i+1) * frame_step # current solver step
            lower = max(0, n - tail_length*frame_step)
            rgba = seg_colors[lower:n].copy()
            rgba[:,3] = seg_alphas[:n-lower][::-1] * alphas[i] # oldest segment first
            mesh_rgba[:,3] = alphas[i]
            all_segs = np.concatenate([mesh_segs, segs[lower:n]])
            all_rgba = np.concatenate([mesh_rgba, rgba])
            all_lw = np.concatenate([mesh_lw, np.full(n-lower, line_width)])

            ax.view_init(elev=elev, azim=azim+angles[i])
            # depth of each segment's midpoint in the camera's view; draw the farthest first
            mid = all_segs.mean(axis=1)
            mid[len(mesh_segs):] += depth_lift*torus_thickness*seg_normals[lower:n] # sort the line as if just above the surface
            depth = proj3d.proj_transform(mid[:,0],mid[:,1],mid[:,2],ax.get_proj())[2]
            order = np.argsort(depth)[::-1]
            scene.set_segments(all_segs[order])
            scene.set_color(all_rgba[order])
            scene.set_linewidth(all_lw[order])
            head._offsets3d = ([theta_cartesian[n,0]],[theta_cartesian[n,1]],[theta_cartesian[n,2]])
            head.set_alpha(alphas[i])
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())
            frame[sr0-r0:sr1-r0, sc0-c0:sc1-c0] = img[sr0:sr1, sc0:sc1, :3]
            writer.append_data(frame)
            print('writing frame '+str(i+1)+'/'+str(nframes),end='\r')

    plt.close(fig)
    gc.collect() # free the figure right away before the next movie starts
    print('\ndone! saved to '+output_path)

# animate_torus_mp4('torus.mp4', tot_time=60, rot_speed=1, fade=2, dpi=512)
# longer tail and stronger coupling:
# animate_torus_mp4('torus.mp4', tot_time=60, rot_speed=1, tail_length=150, K1=0.2, K2=0.5, fade=2, dpi=512)
