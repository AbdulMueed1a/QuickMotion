"""Stage actual presentation timestamps at the model's trained30fps."""
from pathlib import Path
import math
import numpy as np


def model_frame_map(source_times,duration):
    times=np.asarray(source_times,dtype=float)
    if times.ndim!=1 or len(times)<1 or not np.isfinite(times).all() or times[0]!=0 or np.any(np.diff(times)<=0):
        raise ValueError('Video needs finite increasing presentation timestamps starting at zero')
    if not np.isfinite(duration) or duration<=times[-1]:
        raise ValueError('Source duration must extend beyond its last frame')
    model_times=np.arange(max(1,math.ceil(duration*30-1e-9)))/30
    upper=np.clip(np.searchsorted(times,model_times),0,len(times)-1)
    lower=np.maximum(0,upper-1)
    # Exact midpoint ties choose the earlier frame despite floating-point subtraction noise.
    selected=np.where(abs(model_times-times[lower])<=abs(times[upper]-model_times)+1e-12,lower,upper)
    return model_times,selected


def stage_video(source,path):
    import av
    source,path=Path(source),Path(path)
    if path.exists(): raise FileExistsError(path)
    timestamps=[]
    rotations=[]
    with av.open(str(source)) as container:
        stream=container.streams.video[0]
        if stream.sample_aspect_ratio not in (None,0,1):
            raise ValueError('Non-square source pixels require explicit image/intrinsics calibration')
        for frame in container.decode(video=0):
            if frame.time is None: raise ValueError('Source frame has no presentation timestamp')
            matrix=frame.side_data.get('DISPLAYMATRIX')
            if matrix is not None:
                linear=np.frombuffer(bytes(matrix),dtype=np.int32).reshape(3,3)[:2,:2].astype(float)/65536
                if np.linalg.det(linear)<0 or not np.allclose(linear.T@linear,np.eye(2),atol=1e-5):
                    raise ValueError('Mirrored or scaled display matrices require explicit upright video preparation')
            timestamps.append(float(frame.time))
            rotations.append(float(frame.rotation))
        if not timestamps: raise ValueError('Video contains no decoded frames')
        last_duration=float(frame.duration*frame.time_base) if frame.duration else None
    relative=np.array(timestamps)-timestamps[0]
    if not np.allclose(rotations,rotations[0]) or abs(rotations[0]/90-round(rotations[0]/90))>1e-6:
        raise ValueError('Source display rotation must be constant in90-degree increments')
    if last_duration is None:
        if len(relative)<2: raise ValueError('Single-frame source has no known duration')
        last_duration=float(np.median(np.diff(relative)))
        end_duration_source='median frame spacing; last-frame duration unavailable'
    else: end_duration_source='decoded last-frame duration'
    duration=float(relative[-1]+last_duration)
    model_times,selected=model_frame_map(relative,duration)
    path.parent.mkdir(parents=True,exist_ok=True)
    output_index=0
    with av.open(str(source)) as container,av.open(str(path),'w') as output:
        encoder=None
        for source_index,frame in enumerate(container.decode(video=0)):
            if output_index>=len(selected): break
            if source_index!=selected[output_index]: continue
            image=np.rot90(frame.to_ndarray(format='rgb24'),round(rotations[0]/90)%4).copy()
            if encoder is None:
                encoder=output.add_stream('libx264',rate=30)
                encoder.height,encoder.width=image.shape[:2]
                encoder.pix_fmt='yuv420p' if all(v%2==0 for v in image.shape[:2]) else 'yuv444p'
                encoder.options={'crf':'18','preset':'veryfast'}
            while output_index<len(selected) and selected[output_index]==source_index:
                for packet in encoder.encode(av.VideoFrame.from_ndarray(image,format='rgb24')): output.mux(packet)
                output_index+=1
        if output_index!=len(selected): raise RuntimeError('Source changed or failed decoding during staging')
        for packet in encoder.encode(): output.mux(packet)
    np.savez_compressed(path.with_suffix('.timing.npz'),source_absolute_timestamps=np.array(timestamps),
        source_timestamps=relative,model_timestamps=model_times,source_frame_indices=selected)
    return dict(source_frames=len(relative),model_frames=len(model_times),model_fps=30,
        duration_seconds=duration,display_rotation_ccw_degrees=rotations[0],
        last_frame_duration_source=end_duration_source,staged_size=[encoder.width,encoder.height],
        maximum_source_sampling_offset_seconds=float(np.max(abs(relative[selected]-model_times))))
