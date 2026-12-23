import nuke

import ck2_nuke

_m = nuke.menu("Nodes").addMenu("CorridorKey")
for _bar in (nuke.menu("Nuke").addMenu("CorridorKey"), _m):
    _bar.addCommand("Key selected Read…", ck2_nuke.key_selected)
    _bar.addCommand("Remove with a mask…", ck2_nuke.remove_selected)
