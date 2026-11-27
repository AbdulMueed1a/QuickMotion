"""Basic readability checks, without judging the person's pose or movement."""
from pathlib import Path


def inspect_video(path):
    import av
    try:
        with av.open(str(path)) as movie:
            if not movie.streams.video:
                raise ValueError('This file contains no video. Choose a video with a visible person.')
            stream = movie.streams.video[0]
            decoded = movie.decode(video=0)
            first = next(decoded, None)
            second = next(decoded, None)
            if first is None or second is None:
                raise ValueError('The video is empty or too short. Choose a video containing multiple frames.')
            return dict(width=first.width,height=first.height,duration=float(stream.duration*stream.time_base) if stream.duration else 0)
    except av.error.FFmpegError as error:
        raise ValueError('This video could not be read. Try exporting it as MP4 and upload again.') from error


def processing_error(lines, code):
    text='\n'.join(lines)
    if 'track_id = id_sorted[0]' in text and 'IndexError' in text:
        return 'No person was detected. Try footage with a clearly visible person.'
    if 'Video needs finite increasing presentation timestamps' in text:
        return 'The video timestamps could not be read. Re-export it as MP4 and try again.'
    return 'Processing could not finish. Try again; if it repeats, try another video.'
