import numpy as np
import matplotlib.pyplot as plt
import random
import math
import imageio.v2 as imageio
import gc


def animate_fractal_mp4(output_path,tot_time,n=2,contraction=0.9,kappa=4,n_iter=100000,n_hill=3,
                        xmin=-1,xmax=1,ymin=-1,ymax=1,point_size=0.1,cmap='viridis',
                        fade=False,fps=30,dpi=150,aspect=(16,9),limit_burn_in=1000):
    # output_path is the path of the mp4 file to write, e.g. 'fractal.mp4'
    # tot_time is the total time in seconds of the movie
    # fps is the frames per second, assuming default of 30
    # n is the number of affine transformations, default = 2
    # contraction is the operator norm each transformation's linear part is rescaled to, must be less than one, default = 0.9
    # kappa is the condition number limit so the matrices aren't nearly singular, default = 4
    #      (uh i think 4 is good for two affine transformations)
    # n_iter is the number of iterations of the transformations, i.e. how many points get plotted, default = 100000
    # n_hill is the hill coefficient for how fast points appear: the number shown follows a hill curve
    #      with its half point halfway through the movie, renormalized so all n_iter points show by the end, default = 3
    # xmin,xmax / ymin,ymax is the box the initial point is drawn from, defaults -1,1 / -1,1
    # point_size is the scatter point size, default = 0.1
    # cmap colours the points by which transformation made them; the colours are layered by transformation,
    #      0 at the bottom and n-1 on top, the same in every frame
    # fade is default false but if a number it fades the movie out over that many seconds before the end
    # dpi sets the resolution: the frame is about 8.5*dpi pixels tall
    # aspect is the (width, height) ratio of the video, default (16,9); the plot limits are fit to the
    #      fractal so it fills as much of that frame as it can
    # limit_burn_in is how many early points to leave out when fitting the limits, default = 1000, so a far-off
    #      initial point doesn't shrink the fractal; those early points are still plotted, but may fall off screen

    if contraction >= 1:
        print('error: contraction must be less than one')
        return

    # time stuff
    nframes = int(round(tot_time * fps)) # seconds * fps

    # fade: per-frame opacity, 1 until the fade starts, then ramping down to 0
    alphas = np.ones(nframes)
    if fade != False:
        if fade >= tot_time:
            print('error: fade time should be less than the total time')
            return
        fade_start = int(round((tot_time - fade) * fps))
        alphas[fade_start:] = np.linspace(1,0,nframes-fade_start)

    # generate normalized affine transformations
    A_dict = {}
    for i in range(n):
        # just preassigning an infinite condition number so the loop always runs once
        kappa_test = np.inf
        while kappa_test>=kappa:
            A = np.array([[0.5-random.random(), 0.5-random.random(), 0.5-random.random()],
                          [0.5-random.random(), 0.5-random.random(), 0.5-random.random()],
                          [0                  , 0                  , 1                  ]])
            # rescale the linear part so its operator norm equals contraction
            op_norm = np.linalg.norm(A[:2,:2], ord=2)
            A[:2,:2] *= contraction / op_norm
            kappa_test=np.linalg.cond(A)

        # add to dictionary
        A_dict["A"+str(i)] = A

    # initial point
    v0 = [np.random.uniform(xmin, xmax), np.random.uniform(ymin, ymax)]

    print('iterating transformations...\n')
    out = np.zeros((2,n_iter+1))
    out[:,0] = v0
    colors = np.zeros(n_iter+1, dtype=int)
    for i in range(1,n_iter+1):
        choice = random.randrange(n)
        colors[i] = choice
        A = A_dict["A"+str(choice)]
        out[:,i] = A[:2,:2]@out[:,i-1] + A[:2,2]
    print('iteration complete.\n')

    # precompute indices for plot
    # cursed but im gonna use the hill equation to determine the speed so its nonuniform
    k_half       = (tot_time * fps) / 2
    domain       = np.arange(0,nframes,1)
    plot_indices = n_iter*((domain**n_hill) / (domain**n_hill + k_half**n_hill))
    plot_indices = plot_indices*(n_iter/plot_indices[-1]) # renormalize to reach n_iter by end
    plot_indices = plot_indices.astype(int)

    # frame size: about 8.5*dpi pixels tall, exactly the given aspect ratio, both sides multiples of 8
    # (16:9 -> 128n x 72n, so 1280x720 at n=10 and 1920x1080 at n=15)
    g = math.gcd(aspect[0],aspect[1])
    aw, ah = aspect[0]//g, aspect[1]//g
    step = 1
    while (aw*step) % 8 or (ah*step) % 8:
        step += 1
    n_size = max(int(round(8.5*dpi/(ah*step))), 1)
    w, h = aw*step*n_size, ah*step*n_size
    print('frame size: '+str(w)+' x '+str(h)+'\n')

    # limits: the box around every point, plus a margin, widened on its short side to the frame's
    # aspect ratio so x and y stay on the same scale and the fractal fills as much of the frame as it can
    # (skipping the first limit_burn_in points, the path in from the initial point)
    pad = 0.04 # margin around the fractal, as a fraction of its size
    fit = out[:, min(limit_burn_in, n_iter):]
    x_lo, x_hi = fit[0].min(), fit[0].max()
    y_lo, y_hi = fit[1].min(), fit[1].max()
    x_c, y_c = (x_lo+x_hi)/2, (y_lo+y_hi)/2
    x_half = (x_hi-x_lo)/2*(1+2*pad)
    y_half = (y_hi-y_lo)/2*(1+2*pad)
    if x_half/y_half < w/h:
        x_half = y_half*w/h
    else:
        y_half = x_half*h/w

    # build the figure, axes and one scatter per transformation ONCE; every frame below only updates them
    fig = plt.figure(figsize=(w/dpi,h/dpi),dpi=dpi)
    ax = fig.add_axes([0,0,1,1]) # axes fill the figure, so the limits above fill the frame
    ax.set_xlim(x_c-x_half, x_c+x_half)
    ax.set_ylim(y_c-y_half, y_c+y_half)
    ax.set_axis_off()
    # each transformation's points in the order they were made, so a frame just takes the first few of each
    layer_idx = [np.where(colors==j)[0] for j in range(n)]
    layer_pts = [out[:,idx].T for idx in layer_idx]
    layer_rgba = plt.get_cmap(cmap)(np.linspace(0,1,n) if n > 1 else [0])
    scats = [ax.scatter([],[],s=point_size,color=layer_rgba[j],edgecolors='none',zorder=j) for j in range(n)]

    # write frames: show the first plot_indices[i] points, layered by transformation, redraw, append
    with imageio.get_writer(output_path,fps=fps,codec='libx264',quality=8,macro_block_size=8) as writer:
        for i in range(nframes):
            for j in range(n):
                n_shown = np.searchsorted(layer_idx[j], plot_indices[i]) # this layer's points made before plot_indices[i]
                scats[j].set_offsets(layer_pts[j][:n_shown])
                scats[j].set_alpha(alphas[i])
            fig.canvas.draw()
            writer.append_data(np.asarray(fig.canvas.buffer_rgba())[:h,:w,:3])
            print('writing frame '+str(i+1)+'/'+str(nframes),end='\r')

    plt.close(fig)
    gc.collect() # free the figure right away before the next movie starts
    print('\ndone! saved to '+output_path)

# animate_fractal_mp4('fractal.mp4', tot_time=30)
# three transformations, slower build-up, fade out at the end:
# animate_fractal_mp4('fractal.mp4', tot_time=30, n=3, n_hill=5, fade=2, dpi=256)
