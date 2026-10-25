"""CPU-only selection and official-label isolation contracts; synthetic inputs."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from . import data


class DataContracts(unittest.TestCase):
    def row(self,i,doc=None):
        return dict(question_id=f'q{i}',doc_no=str(i if doc is None else doc),
                    question='What was Entity revenue in2020?',question_type='extract',
                    task_tag='Understanding',total_pages=40)

    def eligibility(self,row):
        p=row['question'].index('2020')
        return dict(eligible=True,reason='Synthetic single-value question with explicit year.',
                    explicit_conditions=[dict(type='year',text='2020',start=p,end=p+4)])

    def test_excluded_t037_row_never_json_decoded(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'metadata.jsonl'
            permitted=self.row(1);permitted.update(answer='PRIVATE',evidence_pages=[3])
            # Malformed answer deliberately proves excluded full JSON is never parsed.
            p.write_text('{"doc_no":"excluded","answer":UNREAD_INVALID_JSON}\n'+json.dumps(permitted)+'\n')
            rows,receipt=data.public_metadata(p,{'excluded'},expected_sha256=None)
        self.assertEqual(rows,[self.row(1)])
        self.assertEqual(receipt['excluded_t037_questions'],1)
        self.assertNotIn('answer',rows[0]);self.assertNotIn('evidence_pages',rows[0])

    def test_pinned_metadata_mismatch_blocks_before_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'metadata.jsonl';p.write_text(json.dumps(self.row(1))+'\n')
            with self.assertRaisesRegex(ValueError,'Pinned official'):
                data.public_metadata(p,set(),expected_sha256='wrong')

    def test_native_json_value_hash_preserves_type(self):
        self.assertNotEqual(data.value_sha256(7),data.value_sha256('7'))
        self.assertNotEqual(data.value_sha256(7),data.value_sha256(7.0))
        self.assertEqual(data.value_sha256({'b':2,'a':1}),data.value_sha256({'a':1,'b':2}))

    def test_physical_cap_uses_sha_even_for_different_aliases(self):
        rows=[self.row(i) for i in range(10)]
        eligibility={r['question_id']:self.eligibility(r) for r in rows}
        identities={str(i):dict(status='accepted',sha256='same-sha') for i in range(10)}
        chosen,decisions=data.fixed_selection(rows,eligibility,identities)
        self.assertEqual(len(chosen),2)
        self.assertEqual(sum(d['reason']=='physical_pdf_question_cap' for d in decisions),8)

    def test_order_and80_limit_independent_of_input_order(self):
        rows=[self.row(i) for i in range(120)]
        eligibility={r['question_id']:self.eligibility(r) for r in rows}
        identities={str(i):dict(status='accepted',sha256=str(i)) for i in range(120)}
        first,decisions=data.fixed_selection(rows,eligibility,identities)
        second,_=data.fixed_selection(rows[::-1],eligibility,identities)
        self.assertEqual(first,second);self.assertEqual(len(first),80)
        self.assertEqual(sum(d['reason']=='fixed_question_limit' for d in decisions),40)
        self.assertEqual([r['selection_rank'] for r in first],sorted(r['selection_rank'] for r in first))

    def test_labels_or_predictions_cannot_enter_selection(self):
        for field in ('answer','evidence_pages','prediction','correctness','answer_format'):
            row=self.row(1);row[field]='private'
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'nonpublic'):
                data.fixed_selection([row],{'q1':self.eligibility(row)},{'1':dict(status='accepted',sha256='one')})

    def test_condition_has_exact_question_offsets(self):
        row=self.row(1);item=self.eligibility(row)['explicit_conditions'][0]
        self.assertEqual(data.validate_conditions(row['question'],[item]),[item])
        for update in (dict(text='2021'),dict(start=True),dict(type='confidence'),dict(end=999)):
            with self.subTest(update=update),self.assertRaises(ValueError):
                data.validate_conditions(row['question'],[dict(item,**update)])

    def test_identity_failure_is_only_allowed_document_replacement_reason(self):
        rows=[self.row(i) for i in range(3)]
        eligibility={r['question_id']:self.eligibility(r) for r in rows}
        identities={str(i):dict(status='excluded',reason='sha256_duplicate') for i in range(3)}
        chosen,decisions=data.fixed_selection(rows,eligibility,identities)
        self.assertFalse(chosen)
        self.assertEqual({d['reason'] for d in decisions},{'identity_or_availability_exclusion'})

    def test_question_only_rejection_does_not_require_source_body_or_answer(self):
        row=self.row(1)
        chosen,decisions=data.fixed_selection([row],{'q1':dict(eligible=False,reason='Multi-answer question.')},{})
        self.assertFalse(chosen);self.assertEqual(decisions[0]['reason'],'question_ineligible')

    def test_all_question_eligibility_decisions_must_be_present(self):
        with self.assertRaises(KeyError):data.fixed_selection([self.row(1)],{},{})

    def test_official_duplicate_question_id_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'metadata.jsonl';p.write_text((json.dumps(self.row(1))+'\n')*2)
            with self.assertRaisesRegex(ValueError,'duplicate official'):
                data.public_metadata(p,set(),expected_sha256=None)

    def test_frozen_cap_cannot_be_relaxed(self):
        for cap,pdfcap in ((81,2),(80,3),(40,1)):
            with self.subTest(cap=cap,pdfcap=pdfcap),self.assertRaises(ValueError):
                data.fixed_selection([],{}, {},maximum=cap,per_pdf=pdfcap)




    def test_invalid_reference_annotations_are_unknown_without_repair(self):
        for pages in (None,[],[0],[41],[True],['2'],[2,2]):
            before=data.canonical(pages)
            with self.subTest(pages=pages):
                self.assertEqual(data.reference_annotation_status(pages,40)['status'],'unknown_invalid_or_missing_reference')
                self.assertEqual(data.canonical(pages),before)
        self.assertEqual(data.reference_annotation_status([3,1],40)['status'],'valid_indices_not_semantically_certified')


class FrozenCohortContracts(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        self.temp=tempfile.TemporaryDirectory(prefix='t039-freeze-test-')
        self.base=Path(self.temp.name);self.art=self.base/'art';self.out=self.base/'out';self.source=self.base/'source'
        self.art.mkdir();self.out.mkdir();(self.source/'official').mkdir(parents=True)
        import time
        now=time.time();data.write_json(self.out/'study_start.json',dict(start_unix=now,deadline_unix=now+86400))
        self.patches=[patch.object(data,'ART',self.art),patch.object(data,'OUT',self.out),patch.object(data,'SOURCE_ART',self.source),patch.object(data,'t037_excluded_docs',return_value={'old-excluded'})]
        for p in self.patches:p.start()

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()

    def prepare(self,n):
        from unittest.mock import patch
        self.public=[];review=[];identities={};original=[]
        for i in range(n):
            row=DataContracts().row(i);self.public.append(row)
            eligibility=DataContracts().eligibility(row)
            pdf=self.source/f'{i}.pdf';pdf.write_bytes(f'pdf-original-{i}'.encode())
            identities[str(i)]=dict(status='accepted',path=str(pdf),sha256=data.sha256(pdf),pages=40)
            review.append(dict(question_id=row['question_id'],question_sha256=data.value_sha256(row['question']),doc_no=str(i),eligibility=eligibility))
            answer=[0,3.25,['explicit','components'],'native answer'][i%4]
            original.append(dict(row,answer=answer,evidence_pages=[2],answer_format=None,detailed_evidences={'native':'preserved'}))
        # An excluded malformed label must stay unread even at label transfer.
        metadata=self.source/'official'/data.METADATA_NAME
        metadata.write_text('{"doc_no":"old-excluded","answer":UNREAD}\n'+''.join(json.dumps(r)+'\n' for r in original))
        review_path=self.art/'question_eligibility.jsonl';data.write_jsonl(review_path,review)
        data.write_jsonl(self.art/'question_review_table.jsonl',self.public)
        data.write_json(self.out/'question_eligibility_freeze.json',dict(eligibility_path=str(review_path),eligibility_sha256=data.sha256(review_path)))
        data.write_json(self.out/'identity_audit.json',dict(identities=identities,eligibility_sha256=data.sha256(review_path)))
        data.write_json(self.out/'preselection_inventory.json',{})
        data.write_json(self.out/'source_archive_binding.json',{})
        data.write_json(self.out/'prior_identity_references.json',dict(fingerprint_only_history=[]))
        protocol=self.base/'protocol.md';protocol.write_text('Registered synthetic test protocol')
        def synthetic_identity_features(cohort):
            data.write_json(self.out/'identity_feature_availability.json',dict(synthetic_fixture=True))
        with patch.object(data,'public_metadata',return_value=(self.public,{})), \
             patch.object(data,'identity_features',side_effect=synthetic_identity_features):
            receipt=data.freeze_cohort(protocol)
        return receipt,original

    def authorization(self,receipt):
        return dict(label_transfer_authorized=True,authorized_by='root',committed_identity_commit='1234567',
                    cohort_sha256=data.sha256(Path(receipt['cohort']['path'])),
                    selection_receipt_sha256=data.sha256(self.out/'selection_receipt.json'),
                    data_source_sha256=data.sha256(Path(data.__file__)))

    def test_forty_questions_forty_pdfs_pass_without_filling_to80(self):
        receipt,_=self.prepare(40)
        self.assertEqual(receipt['questions'],40);self.assertEqual(receipt['physical_pdfs'],40)
        self.assertFalse(receipt['labels_opened']);self.assertFalse((self.art/'labels.jsonl').exists())
        self.assertTrue(all('answer' not in r and 'evidence_pages' not in r for r in data.jsonl(self.art/'cohort.jsonl')))

    def test_thirtynine_physical_pdfs_stop_without_label_transfer(self):
        with self.assertRaisesRegex(RuntimeError,'minimum40PDF'):self.prepare(39)
        self.assertFalse((self.art/'cohort.jsonl').exists());self.assertFalse((self.art/'labels.jsonl').exists())

    def test_no_labels_open_before_explicit_bound_root_commit_authorization(self):
        receipt,_=self.prepare(40)
        for update in (dict(label_transfer_authorized=False),dict(committed_identity_commit=None),dict(data_source_sha256='wrong'),dict(cohort_sha256='wrong')):
            auth=dict(self.authorization(receipt),**update)
            with self.subTest(update=update),self.assertRaisesRegex(ValueError,'post-commit root authorization'):
                data.join_labels(auth)
        self.assertFalse((self.art/'labels.jsonl').exists())

    def test_post_commit_native_labels_preserved_and_identity_freeze_unchanged(self):
        receipt,original=self.prepare(40);original_identity=data.sha256(self.out/'cohort_identity.jsonl')
        result=data.join_labels(self.authorization(receipt));labels=data.jsonl(self.art/'labels.jsonl')
        official={r['question_id']:r for r in original}
        for row in labels:
            expected=official[row['question_id']]['answer']
            self.assertEqual(row['answer'],expected);self.assertIs(type(row['answer']),type(expected))
            self.assertEqual(row['answer_sha256'],data.value_sha256(expected))
        self.assertEqual(data.sha256(self.out/'cohort_identity.jsonl'),original_identity)
        self.assertEqual(result['t037_answer_rows_decoded'],0)
        self.assertEqual(result['questions'],40)

    def test_metadata_mutation_after_identity_freeze_blocks_labels(self):
        receipt,_=self.prepare(40)
        with (self.source/'official'/data.METADATA_NAME).open('a') as f:f.write('\n')
        with self.assertRaisesRegex(ValueError,'Prelabel frozen input changed'):
            data.join_labels(self.authorization(receipt))
        self.assertFalse((self.art/'labels.jsonl').exists())


if __name__=='__main__':unittest.main()
