import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/epbehren/purdue/ece569-fall2025/Lab4/ws4/src/install/msee22_description'
