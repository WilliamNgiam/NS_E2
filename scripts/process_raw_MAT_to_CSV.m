% Process data for NS

dataDir = "/Users/will.ngiam/Documents/1 RESEARCH/11 Areas/2026 Honours/NS_E2/data/raw_data";
cd(dataDir);

allFiles = what;
allFiles = allFiles.mat;
load(allFiles{1})
nFiles = numel(allFiles);

dataMat = NaN(600,12);

for thisFile = 9 %1:nFiles

    load(allFiles{thisFile});
    [~,filename,~] = fileparts(allFiles{thisFile});
    participantID = ceil(thisFile/5);

    for thisTrial = 1:600

        setSize = data.trialSetSize(thisTrial);
        testedItem = data.testedItem(thisTrial);
        target = data.trialAngles_rad(thisTrial,data.testedItem(thisTrial));
        nontargets = NaN(1,5);

        if setSize ~= 1

            nontargetsOrder = circshift(1:setSize,-testedItem);
            nontargetsOrder(setSize) = [];
            nontargets(1:setSize-1) = data.trialAngles_rad(thisTrial,nontargetsOrder);

        end

        response = data.allResponses(thisTrial);
        error = data.allErrors(thisTrial);

        dataMat(thisTrial,:) = [participantID, str2num(participant.sessionNumber), thisTrial, setSize, target, nontargets, response, error];

    end

    writematrix(dataMat,[filename '.csv']);

end