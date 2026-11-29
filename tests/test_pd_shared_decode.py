import unittest
from types import SimpleNamespace

from nanovllm.pd.shared_decode import DecodeBroker, run_shared_decode_loop


def header(producer, index, count=1):
    return dict(index=index, case_ids=[f'{producer}-{index}-{i}' for i in range(count)])


class SharedBrokerTests(unittest.TestCase):
    def test_one_producer_can_use_every_decoder(self):
        b = DecodeBroker(20, 8)
        targets = []
        for i, d in enumerate(range(4,8)):
            t = b.submit(2, header(2,i), 4)
            item = b.take(d,20,8)
            self.assertEqual(item['ticket'],t)
            targets.append(b.wait_assignment(t,.01))
            b.imported(t,d);b.wait_imported(t,.01)
        self.assertEqual(targets,[4,5,6,7])

    def test_capacity_and_load_prevent_oversubscription(self):
        b = DecodeBroker(20,2)
        t = b.submit(0,header(0,0,2),20)
        b.take(4,20,2)
        with self.assertRaises(ValueError):b.take(4,20,2)
        b.imported(t,4);b.wait_imported(t,.01)
        t2=b.submit(1,header(1,0),10)
        self.assertIsNone(b.take(4,0,0))
        self.assertEqual(b.take(5,20,2)['ticket'],t2)
        self.assertEqual(b.snapshot()['assignments'][-1]['decoder'],5)

    def test_idle_workers_exit_only_after_every_producer_finishes(self):
        b=DecodeBroker(20,8)
        for p in range(3):b.producer_done(p,0)
        self.assertIsNone(b.take(4,20,8))
        b.producer_done(3,0)
        self.assertEqual(b.take(7,20,8),{'kind':'end'})

    def test_completion_duplicate_and_invalid_admission(self):
        b=DecodeBroker(20,8)
        t=b.submit(0,header(0,0),10)
        with self.assertRaises(ValueError):b.producer_done(0,1)
        with self.assertRaises(ValueError):b.submit(1,dict(index=0,case_ids=['0-0-0']),10)
        with self.assertRaises(ValueError):b.submit(1,header(1,0),21)
        with self.assertRaises(TimeoutError):b.wait_assignment(t,.001)
        b.take(4,20,8)
        with self.assertRaises(ValueError):b.imported(t,5)
        b.imported(t,4);b.wait_imported(t,.01);b.producer_done(0,1)
        with self.assertRaises(ValueError):b.submit(0,header(0,1),1)

    def test_freed_capacity_is_reused_for_another_producer(self):
        b=DecodeBroker(20,1)
        for p,d in zip(range(4),range(4,8)):
            t=b.submit(p,header(p,0),20);b.take(d,20,1)
            b.imported(t,d);b.wait_imported(t,.01)
        t=b.submit(3,header(3,1),20)
        self.assertEqual(b.take(4,20,1)['ticket'],t)
        self.assertEqual(b.wait_assignment(t,.01),4)


class FakeSeq:
    def __init__(self,i):self.seq_id=i;self.tokens=[]
    def append_token(self,t):self.tokens.append(t)


class SharedLoopTests(unittest.TestCase):
    def test_new_request_joins_unfinished_request_and_eos_releases_slots(self):
        free=set(range(4)); released=[]; calls=[]
        manager=SimpleNamespace(free_block_ids=free)
        def release(seq):free.add(seq.seq_id);released.append(seq.seq_id)
        manager.deallocate=release
        class Broker:
            submitted=0
            def take(self,rank,pages,slots):
                # A arrives first. B arrives after A has generated one decode token.
                if self.submitted==0 or (self.submitted==1 and len(calls)>=1):
                    n=self.submitted;self.submitted+=1
                    return dict(ticket=str(n),producer=n)
                if self.submitted==2:return {'kind':'end'}
                return None
            def imported(self,ticket,rank):pass
            def wait_for_work(self,timeout):pass
        def receive(item):
            i=item['producer'];free.remove(i)
            return [FakeSeq(i)],dict(case_ids=[str(i)],first=[1],prefill_instance=i,
                                     consumer_first_ready=0)
        def forward(seqs,prefill):
            calls.append([s.seq_id for s in seqs])
            return [9 if s.seq_id==0 else 2 for s in seqs] if len(calls)>1 else [2]
        feedback=[]
        reports,steps=run_shared_decode_loop(broker=Broker(),rank=4,manager=manager,
                         max_requests=2,receive=receive,forward=forward,eos=9,ignore_eos=False,
                         output_tokens=4,sync=lambda:None,
                         on_length_complete=lambda cid,n:feedback.append((cid,n)))
        self.assertEqual(feedback,[('0',3),('1',4)])
        self.assertEqual(calls[:2],[[0],[0,1]])
        self.assertEqual(reports[0]['token_ids'],[[1,2,9]])
        self.assertEqual(reports[1]['token_ids'],[[1,2,2,2]])
        self.assertEqual(sorted(released),[0,1])
        self.assertEqual(len(free),4)
        self.assertEqual(steps[1]['producers'],[0,1])

    def test_one_token_output_needs_no_decode_forward(self):
        free=set(range(2));released=[]
        manager=SimpleNamespace(free_block_ids=free)
        manager.deallocate=lambda seq:(free.add(seq.seq_id),released.append(seq.seq_id))
        class Broker:
            sent=False
            def take(self,*args):
                if self.sent:return {'kind':'end'}
                self.sent=True;return dict(ticket='0')
            def imported(self,*args):pass
        def receive(item):
            free.remove(0)
            return [FakeSeq(0)],dict(case_ids=['x'],first=[1],prefill_instance=2,consumer_first_ready=1)
        def forward(*args):raise AssertionError('Unexpected decode')
        feedback=[]
        reports,steps=run_shared_decode_loop(broker=Broker(),rank=7,manager=manager,
                          max_requests=2,receive=receive,forward=forward,eos=9,ignore_eos=True,
                          output_tokens=1,sync=lambda:None,
                          on_length_complete=lambda cid,n:feedback.append((cid,n)))
        self.assertEqual(feedback,[('x',1)])
        self.assertEqual(reports[0]['completion_times'],[1])
        self.assertEqual(released,[0]);self.assertEqual(steps,[])
