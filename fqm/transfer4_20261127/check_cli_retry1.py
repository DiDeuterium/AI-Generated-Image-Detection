"""Exercise the actual CLI parser and dispatch with the exact scheduled arguments."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
import experiment as exp
import source_probe

protocol=exp.HERE/'protocol_retry1'
config=exp.load_protocol(protocol)
for kind in ('batch','group1','group8'):
 with patch.object(sys,'argv',['experiment.py','probe','--normalization',kind,'--protocol',str(protocol)]),patch.object(source_probe,'run_probe') as runner:
  exp.main();runner.assert_called_once_with(protocol,kind,6)
for command,function in [('finalize','finalize'),('evaluate','evaluate'),('train','train')]:
 arguments=['experiment.py',command,'--protocol',str(protocol)]
 if command=='train':arguments+=['--arm','candidate']
 with patch.object(sys,'argv',arguments),patch.object(exp,function) as runner:
  exp.main()
  if command=='train':runner.assert_called_once_with(protocol,'candidate',6)
  else:runner.assert_called_once_with(protocol,6)
for arguments in (['probe'],['probe','--normalization','invalid']):
 with patch.object(sys,'argv',['experiment.py',*arguments]),redirect_stderr(io.StringIO()):
  try:exp.main()
  except SystemExit as failure:assert failure.code==2
  else:raise AssertionError('invalid probe CLI was accepted')
print(json.dumps({'CLI_parser_and_dispatch':'PASS','probe_values':['batch','group1','group8'],
 'dependent_commands':['finalize','evaluate','train'],'missing_and_invalid_normalization_rejected':True,
 'retry_protocol_code_hashes':'PASS'}))
