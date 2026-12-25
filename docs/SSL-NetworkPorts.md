# NETWORK

This files covers the default ports for major SSL communications

For Detail Protobuf files please see [proto2](/src/team_control/network/proto2/)

[vision](/src/team_control/vision/) and [game_controller](/src/team_control/game_controller/) include the different SSL software unique classes and sockets


--- 
DEFAULT IP AND PORTS : 
game Controller broadcast 
group : 224.5.23.1
port : 10003

---
Vision in SSL - Vision 
type : multicast UDP
group : 224.5.23.2
port : 10006

---
Vision in GRSim (Default) 
type : multicast UDP
group : 224.5.23.2
port : 10020

Several matches on one computer: `python -m team_control 127.0.0.1 --ball --match 2` uses ports that are 10 higher
per match (vision 10040, commands 20031), see [ports.py](/src/team_control/network/ports.py). The grSim of that match
needs the same ports in its settings, and `127.0.0.1` as vision address, so that the data stays in the computer.

---
Vision Tracker Multicast 
group : 224.5.23.2 
port : 10010

Auto-Ref
ip : local
port : 10007
trusted-keeys-dir : config/trusted_keys/auto_ref


Team 
ip: local
port : 10008
trusted-keys-dir: config/trusted_keys/team


remote control 
ip : local 
port : 10011
trusted-keys-dir: config/trusted_keys/remote-control


game controller Continuous Integration (CI)
ip : local
port : 10009