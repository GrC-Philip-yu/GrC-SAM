"""Shape-compatible task packing; batches never create new decision rounds."""


class DependencyScheduler:
    def groups(self,tasks,chunk_size=None):
        identities=set();views={};groups={}
        for task in tasks:
            if task.key in identities:raise ValueError('Duplicate instance/round/grain task')
            identities.add(task.key)
            previous=views.setdefault(task.session.identity,task.view)
            if previous is not task.view:raise ValueError('Two states for one instance in a decision round')
            key=(task.grain.stage,task.window.side,task.frame.fg.device,task.frame.fg.dtype)
            groups.setdefault(key,[]).append(task)
        for group in groups.values():
            size=chunk_size or len(group)
            for start in range(0,len(group),size):yield group[start:start+size]
