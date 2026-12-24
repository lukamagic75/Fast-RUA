"""Intercept XML-RPC at the transport boundary. No sockets and no controller."""
import sys,unittest,xmlrpc.client
from pathlib import Path
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import arm_io as a
import dump_pose as dp
class TransportChecks(unittest.TestCase):
    def setUp(self):
        self.fake=Mock()
        self.fake.getresponse.return_value.status=200
        self.fake.getresponse.return_value.getheader.return_value='0'
        self.fake.getresponse.return_value.getheader.side_effect=lambda k,d=None:'1' if k=='Content-Length' else None
        self.fake.getresponse.return_value.read.side_effect=[xmlrpc.client.dumps((0,),methodresponse=True).encode(),b'']
        if (dp.ROOT/"lib/live_io.py").is_file():
            self.io=dp.checked_lib("live_io.py",a.IO_PIN)
        else:
            class Local(xmlrpc.client.Transport):
                def __init__(self,*args):super().__init__()
                def request(self,*args):return self.single_request(*args)
            self.io={"OneShotTransport":Local}
        self.d=a.Dispatch()
    def send(self):
        with patch.object(self.io['OneShotTransport'],'make_connection',return_value=self.fake),patch('socket.socket.connect',side_effect=AssertionError("network access")):
            return a.request(self.io,'MoveL',a.rpc_args('MoveL',[0.]*6,[0.]*6,10.),self.d,lambda:None)
    def test_once(self):
        self.assertEqual(self.send(),0)
        self.assertEqual(self.fake.endheaders.call_count,1)
        params,method=xmlrpc.client.loads(self.fake.endheaders.call_args.args[0])
        self.assertEqual((method,len(params)),('MoveL',13))
        self.assertFalse(self.fake.auto_open)
    def test_cancel_during_connect(self):
        self.fake.connect.side_effect=self.d.seal
        with self.assertRaises(ValueError):self.send()
        self.fake.endheaders.assert_not_called()
    def test_error_no_retry(self):
        self.fake.endheaders.side_effect=ConnectionResetError()
        with self.assertRaises(ConnectionResetError):self.send()
        self.assertEqual(self.fake.endheaders.call_count,1)
if __name__=="__main__":unittest.main()
