"""Optional remote sort deployment through the workstation's existing SSH alias."""

_base_ = ["sort.py"]

policy = dict(host="127.0.0.1", port=9000,
              ssh_forward=dict(target="a100-firefly", remote_port=8000))
policy_servers = dict(iclduo=dict(type="openpi", host="127.0.0.1", port=9000))
