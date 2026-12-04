"""Normal official file pages can overlap by one byte; require full report SHA."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import unittest


def module(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


class NormalLogPagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.driver=module('cache_bounded_pressure');cls.collector=module('collect_bounded_pressure')
        samples=[int(cls.driver.hashlib.sha256(str(i).encode()).hexdigest()[:12],16)/31 for i in range(210000)]
        cls.report=dict(status='PASS',run_id='0'*32,groups=[dict(workers=[dict(samples=samples)])])
        output=io.StringIO()
        with contextlib.redirect_stdout(output):cls.driver.emit_report(cls.report)
        cls.text=output.getvalue()
        chunks=[cls.text[i:i+204800]for i in range(0,len(cls.text),204800)]
        # Same 12-page fixed200KiB shape as the captured 2,442,533B real log.
        assert len(chunks)==12
        cls.pages=[dict(request=dict(fsize=len(cls.text.encode())),response=dict(data=dict(
            total=len(chunks),currentPage=i+1,lines=chunk)))for i,chunk in enumerate(reversed(chunks))]
        cls.overlapped=copy.deepcopy(cls.pages)
        for i in range(1,len(cls.overlapped)):
            cls.overlapped[i]['response']['data']['lines']+=cls.pages[i-1]['response']['data']['lines'][0]

    def test_normal_nonoverlap_and_official_inclusive_pages(self):
        for pages in (self.pages,self.overlapped):
            restored,manifest=self.collector.reconstruct_pages(pages)
            self.assertEqual(restored,self.report)
            self.assertEqual(manifest['parts'],len([l for l in self.text.splitlines()if l.startswith('NAVI_CACHE_PRESSURE_RAW_PART=')]))

    def test_missing_page_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'missing_pages'):
            self.collector.reconstruct_pages(self.overlapped[:-1])

    def test_unequal_overlap_is_rejected(self):
        pages=copy.deepcopy(self.overlapped)
        old=pages[1]['response']['data']['lines']
        pages[1]['response']['data']['lines']=old[:-1]+('B'if old[-1]!='B'else'A')
        with self.assertRaisesRegex(ValueError,'official_page_overlap_mismatch'):
            self.collector.reconstruct_pages(pages)

    def test_wrong_fsize_or_page_version_rejected(self):
        pages=copy.deepcopy(self.overlapped);pages[0]['request']['fsize']+=1
        with self.assertRaisesRegex(ValueError,'file_size_changed_during_paging'):
            self.collector.reconstruct_pages(pages)


if __name__=='__main__':unittest.main()
