import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/min/a/krish463/ece569-fall2026/Lab4/ws4/install/msee22_description'
