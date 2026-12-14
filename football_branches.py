"""FastPAN2 simulations from an anonymous formation. No future match frames."""
import json
import time
from football import ROOT
import pan

PLAYS={'turn':'The lime marker wins the ball and races left toward the goal with the ball just ahead of it. The red defenders chase left.', 'wide':'The lime marker gets the ball and passes diagonally down and to the right toward the near wing. The other markers spread wide.', 'steal':'The red marker intercepts the ball and immediately passes back to the right across the halfway line. Red markers race right.'}

def render():
    e=json.loads((ROOT/'event.json').read_text())
    for name,action in PLAYS.items():
        dest=ROOT/name
        if (dest/'output.mp4').exists():continue
        dest.mkdir(exist_ok=True)
        if (dest/'request.json').exists():raise RuntimeError('Check existing generation before retrying')
        direction='left' if e['pred'][2][0]<e['p'][0] else 'right'
        prompt=f"Fixed camera soccer tactics animation. On the grass pitch the white ball just left of the center circle travels {direction} to the closest red and lime discs. {action} Show smooth quick continuous disc movement across the grass like a football strategy board. Keep the same simple flat colored tokens, pitch and stationary camera. One white ball."
        t=time.monotonic()
        gen=pan.reactor.submit(prompt,seconds=5,seed=42,starting_frame=pan.reactor.upload(ROOT/'board.png'))
        (dest/'request.json').write_text(json.dumps(dict(prompt=prompt,id=gen['id'])))
        pan.reactor.download(pan.reactor.wait_for(gen),dest)
        print(name,time.monotonic()-t,flush=True)
if __name__=='__main__':render()
