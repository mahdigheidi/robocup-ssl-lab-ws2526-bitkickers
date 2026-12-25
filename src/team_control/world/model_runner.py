from multiprocessing import Queue
from queue import Empty

from team_control.network.ports import match_label
from team_control.utils.logger import LogSaver
from team_control.vision.field import GeometryData
from team_control.vision.frame import Frame
from team_control.world.model import WorldModel

GC_PERIOD = 0.01  # s, look for game controller packets at least this often


def wm_runner(wm: WorldModel, vision_q: Queue, gc_q: Queue, interval: int = 5):
    logs = LogSaver(id=match_label())
    while True:
        try:
            try:
                # Sleeps until a frame arrives. Asking the queue without a pause took a whole CPU core.
                item = vision_q.get(timeout=GC_PERIOD)
            except Empty:
                item = None
            if isinstance(item, Frame):
                wm.add_new_frame(item)
            elif isinstance(item, GeometryData):
                wm.update_geometry(item)
            elif item is not None:
                logs.warning(f"Recv unexpected item : {item}")

            if not gc_q.empty():
                packet = gc_q.get_nowait()
                wm.update_gc_data(packet)

        except Exception as e:
            logs.error(f"Unexpected Exception caught, {e}")
