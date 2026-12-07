// Beam-spill tank hits with no activity, as a dark-noise overlay for MC (DummyTriggerHitsOverlay OverlayFile).
// Beam event cuts = Doran's BeamCluster_extract/extract_data.C (UBT word 14 in GroupedTriggerWord, beam_good,
// eventTimeTank != 0, BRFFirstPeakFit != 0, BunchRotationOn == 0), then numberOfClusters <= maxClusters and Extended == extended;
// of those, every prescale-th spill is written.
//   root -l -b -q 'slim_beamnoise.C("BeamCluster_4077.root","out.root",0,0,1)'
void slim_beamnoise(const char* in, const char* out, int extended, int maxClusters, int prescale = 1)
{
  TFile fin(in);
  TTree* t = (TTree*)fin.Get("Event");
  if (!t) { printf("SLIM %s no Event tree\n", in); return; }
  const char* sel[] = {"runNumber", "partFileNumber", "eventNumber", "eventTimeTank", "Extended", "numberOfClusters",
                       "beam_ok", "BRFFirstPeakFit", "BunchRotationOn", "GroupedTriggerWord", "beam_THCURR",
                       "beam_pot_875", "beam_E_TOR860"};
  const char* hit[] = {"hitT", "hitPE", "hitChankey"};
  t->SetBranchStatus("*", 0);
  for (auto b : sel) t->SetBranchStatus(b, 1);
  for (auto b : hit) t->SetBranchStatus(b, 1);

  Int_t run, part, evn, ext, ncl, beam_ok, rot;
  ULong64_t ett;
  Double_t brf, thcurr, pot875, pot860;
  std::vector<unsigned int>* gtw = nullptr;
  std::vector<double>* hT = nullptr;
  std::vector<double>* hPE = nullptr;
  std::vector<int>* hCk = nullptr;
  t->SetBranchAddress("runNumber", &run);         t->SetBranchAddress("partFileNumber", &part);
  t->SetBranchAddress("eventNumber", &evn);       t->SetBranchAddress("eventTimeTank", &ett);
  t->SetBranchAddress("Extended", &ext);          t->SetBranchAddress("numberOfClusters", &ncl);
  t->SetBranchAddress("beam_ok", &beam_ok);       t->SetBranchAddress("BRFFirstPeakFit", &brf);
  t->SetBranchAddress("BunchRotationOn", &rot);   t->SetBranchAddress("GroupedTriggerWord", &gtw);
  t->SetBranchAddress("beam_THCURR", &thcurr);    t->SetBranchAddress("beam_pot_875", &pot875);
  t->SetBranchAddress("beam_E_TOR860", &pot860);
  t->SetBranchAddress("hitT", &hT);  t->SetBranchAddress("hitPE", &hPE);  t->SetBranchAddress("hitChankey", &hCk);
  TBranch* bh[] = {t->GetBranch("hitT"), t->GetBranch("hitPE"), t->GetBranch("hitChankey")};
  for (auto b : hit) t->SetBranchStatus(b, 0);

  TFile fout(out, "RECREATE");
  TTree o("Event", "beam spills without tank clusters (overlay)");
  std::vector<double> oT, oPE;
  std::vector<int> oCk;
  o.Branch("runNumber", &run);  o.Branch("partFileNumber", &part);  o.Branch("eventNumber", &evn);
  o.Branch("eventTimeTank", &ett);  o.Branch("Extended", &ext);
  o.Branch("hitT", &oT);  o.Branch("hitPE", &oPE);  o.Branch("hitChankey", &oCk);

  Long64_t n = t->GetEntries(), nbeam = 0, nsel = 0, nkept = 0, nhits = 0;
  double tmax = 0;
  for (Long64_t i = 0; i < n; ++i) {
    t->GetEntry(i);
    bool ubt = false;
    for (auto w : *gtw) if (w == 14) { ubt = true; break; }
    if (!ubt) continue;
    bool good = run >= 4000 ? beam_ok == 1
              : (thcurr > 172 && thcurr < 178 && pot860 > 0.5 && pot860 < 8.0 && pot875 > 0.5 && pot875 < 8.0
                 && (pot875 - pot860) / pot860 < 0.05);
    if (!good || ett == 0 || brf == 0 || rot == 1) continue;
    ++nbeam;
    if (ncl > maxClusters || ext != extended) continue;
    if (nsel++ % prescale != 0) continue;
    for (auto b : bh) b->GetEntry(i, 1);
    oT = *hT;  oPE = *hPE;  oCk = *hCk;
    for (double x : oT) if (x > tmax) tmax = x;
    nhits += oT.size();
    ++nkept;
    o.Fill();
  }
  fout.cd();
  o.Write();
  fout.Close();
  printf("SLIM %s entries %lld beam %lld selected %lld kept %lld hits %lld maxhitT %.1f\n", in, n, nbeam, nsel, nkept, nhits, tmax);
}
