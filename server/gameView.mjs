function isIdentityCard(card) {
  return (
    (card.rank === 'A' && card.suit === 'S')
    || (card.rank === '3' && card.suit === 'S')
  );
}

function identityName(card) {
  return card.rank === 'A' ? '♠A' : '♠3';
}

function identityCards(game, seat, viewerSeat, showAll) {
  const round = game.round;
  if (!round) return null;
  const own = seat === viewerSeat || showAll;
  const seen = new Set();
  if (own) {
    for (const card of round.players[seat].hand) {
      if (isIdentityCard(card)) seen.add(identityName(card));
    }
  }
  for (const play of round.history) {
    if (play.player !== seat) continue;
    for (const card of play.cards) {
      if (isIdentityCard(card)) seen.add(identityName(card));
    }
  }
  return seen.size > 0 ? [...seen].sort().join(' + ') : null;
}

function identityView(game, viewerSeat, seat, showAll = false) {
  const round = game.round;
  if (!round) return { label: '?', tone: 'unknown', revealed: false };
  const cards = identityCards(game, seat, viewerSeat, showAll);
  const seatGroup = round.teams.groups.find((group) => group.includes(seat)) ?? [seat];
  const own = seatGroup.includes(viewerSeat);
  const knownSeats = new Map();
  for (const card of round.players[viewerSeat].hand) {
    if (isIdentityCard(card)) knownSeats.set(card.id, viewerSeat);
  }
  for (const play of round.history) {
    for (const card of play.cards) {
      if (isIdentityCard(card)) knownSeats.set(card.id, play.player);
    }
  }
  const knownCount = knownSeats.size;
  const seatHasCard = [...knownSeats.values()].includes(seat);
  const soloSeat = round.teams.solo ? round.teams.soloSeat : undefined;
  const soloCards = soloSeat === undefined
    ? 0
    : [...knownSeats.values()].filter((holder) => holder === soloSeat).length;
  const soloSeatKnown = soloSeat !== undefined && (
    soloSeat === viewerSeat
    || round.revealedSolo
    || soloCards >= 2
  );
  const isSolo = soloSeat === seat;
  if (showAll) {
    return {
      label: isSolo ? '独' : cards ?? '无',
      tone: isSolo
        ? round.revealedSolo ? 'solo-revealed' : 'solo-hidden'
        : own ? 'own' : 'enemy',
      revealed: isSolo ? round.revealedSolo : false,
    };
  }
  if (isSolo && soloSeatKnown) {
    return {
      label: '独',
      tone: round.revealedSolo ? 'solo-revealed' : 'solo-hidden',
      revealed: round.revealedSolo,
    };
  }
  const teamKnown = seat === viewerSeat
    || seatHasCard
    || soloSeatKnown
    || knownCount >= 2
    || Boolean(round.players[seat].finished);
  if (!teamKnown) return { label: '?', tone: 'unknown', revealed: false };
  return {
    label: cards ?? '无',
    tone: own ? 'own' : 'enemy',
    revealed: false,
  };
}

export function currentActor(game) {
  if (!game) return null;
  if (game.phase === 'playing') return game.round?.turn ?? null;
  if (game.phase === 'returning' && game.inter) {
    const entry = Object.entries(game.inter.pendingReturn).find(([, count]) => count > 0);
    return entry ? Number(entry[0]) : null;
  }
  if (game.phase === 'picking' && game.inter) {
    return game.inter.pickSequence[game.inter.pickIndex] ?? null;
  }
  return null;
}

function seatName(room, seat) {
  const current = room.seats[seat];
  if (current?.name) return current.name;
  return current?.ai ? `AI ${seat + 1}` : `座位 ${seat + 1}`;
}

function publicPlay(play) {
  if (!play) return null;
  return {
    player: play.player,
    cards: play.cards,
    kind: play.combo.kind,
    size: play.combo.size,
    combo: play.combo,
  };
}

export function buildGameView(room, viewerSeat) {
  const game = room.game;
  if (!game || !game.round) return null;
  const round = game.round;
  const showAll = game.phase === 'roundOver' || game.phase === 'matchOver';
  const lastPlay = round.trick.lastPlay;
  const inter = game.inter;
  const result = round.result;
  const setup = room.setup ?? null;
  const tribute = game.lastTribute
    ? {
        plan: game.lastTribute.plan,
        given: game.lastTribute.given,
        received: game.lastTribute.received,
      }
    : null;
  const canRevealNow = Boolean(
    setup
    && setup.phase === 'confirm'
    && round.teams.solo
    && round.teams.soloSeat === viewerSeat
    && !round.revealedSolo,
  );

  return {
    roomCode: room.code,
    roomStatus: room.status,
    phase: game.phase,
    target: game.target,
    scores: game.scores,
    roundNumber: game.roundNumber,
    viewerSeat,
    actor: currentActor(game),
    hand: [...round.players[viewerSeat].hand],
    players: room.seats.map((seat) => {
      const player = round.players[seat.seat];
      return {
        seat: seat.seat,
        name: seatName(room, seat.seat),
        handCount: player.hand.length,
        showHand: showAll && !player.finished ? [...player.hand] : null,
        finished: player.finished,
        place: player.place ?? null,
        score: game.scores[seat.seat] ?? 0,
        isAI: seat.ai,
        connected: seat.connected,
        isYou: seat.seat === viewerSeat,
        identity: identityView(game, viewerSeat, seat.seat, showAll),
      };
    }),
    round: {
      turn: round.turn,
      phase: round.phase,
      firstPlayMade: round.firstPlayMade,
      revealedSolo: round.revealedSolo,
      revealedSoloSeat: round.revealedSolo ? round.teams.soloSeat ?? null : null,
      historyLength: round.history.length,
      history: round.history.map((play) => ({
        player: play.player,
        cards: play.cards,
        combo: play.combo,
      })),
      finishOrder: round.finishOrder,
      trick: {
        leader: round.trick.leader,
        lastPlayer: round.trick.lastPlayer,
        passes: round.trick.passes,
        lastPlay: publicPlay(lastPlay),
      },
      result,
    },
    inter: inter
      ? {
          pendingReturn: inter.pendingReturn,
          returnPool: inter.returnPool,
          pickSequence: inter.pickSequence,
          pickIndex: inter.pickIndex,
          yourNeed: inter.pendingReturn[viewerSeat] ?? 0,
          currentPicker: inter.pickSequence[inter.pickIndex] ?? null,
        }
      : null,
    deadline: setup?.deadline ?? room.gameDeadline ?? null,
    lastPass: room.lastPass ?? null,
    lastPick: room.lastPick ?? null,
    returnInfo: room.returnInfo ?? null,
    pickHoldUntil: room.pickHoldUntil ?? null,
    tribute: game.lastTribute ? { given: game.lastTribute.given, received: game.lastTribute.received } : null,
    setup: setup
      ? {
          phase: setup.phase,
          deadline: setup.deadline ?? null,
          confirmed: [...(setup.confirmed ?? [])],
          youConfirmed: (setup.confirmed ?? []).includes(viewerSeat),
          startedAt: setup.startedAt,
          handReadyAt: setup.handReadyAt,
          giverOrder: [...(setup.giverOrder ?? [])],
          giverIndex: setup.giverIndex ?? 0,
          giver: setup.giverOrder?.[setup.giverIndex] ?? null,
          givenSeats: [...(setup.givenSeats ?? [])],
          receiveConfirmed: [...(setup.receiveConfirmed ?? [])],
          youReceiveConfirmed: (setup.receiveConfirmed ?? []).includes(viewerSeat),
          tribute,
        }
      : null,
    nextRound: room.nextRound
      ? {
          deadline: room.nextRound.deadline,
          confirmed: room.nextRound.confirmed.length,
          youConfirmed: room.nextRound.confirmed.includes(room.seats[viewerSeat]?.userId),
          canConfirm: game.phase === 'roundOver',
        }
      : null,
    canReveal: canRevealNow,
    standings: game.standings,
  };
}


