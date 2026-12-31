import {
  DECK,
  RANK_VALUE,
  RANKS,
  SUITS,
  type Card,
  type GameState,
  type RoundState,
  type Seat,
} from '../../src/game/index.ts';
import {
  ACTION_FEAT_DIM,
  CARD_FEAT_DIM,
  GLOBAL_FEAT_DIM,
  PLAYER_FEAT_DIM,
  legalActions,
  type BridgeAction,
  type BridgePhase,
} from './legalActions.ts';

export interface BridgeObservation {
  readonly phase: BridgePhase;
  readonly global: number[];
  readonly cards: number[][];
  readonly players: number[][];
  readonly actions: BridgeAction[];
}

const PHASE_INDEX: Readonly<Record<string, number>> = {
  lobby: 0,
  returning: 1,
  picking: 2,
  playing: 3,
  roundOver: 4,
  matchOver: 5,
};

function isIdentityCard(card: Card): boolean {
  return (card.rank === 'A' && card.suit === 'S')
    || (card.rank === '3' && card.suit === 'S');
}

function isDiamondFour(card: Card): boolean {
  return card.rank === '4' && card.suit === 'D';
}

function actorSeat(game: GameState): Seat | null {
  if (game.phase === 'playing') return game.round?.turn ?? null;
  if (game.phase === 'returning' && game.inter) {
    const entry = Object.entries(game.inter.pendingReturn)
      .find(([, count]) => count > 0);
    return entry ? Number(entry[0]) as Seat : null;
  }
  if (game.phase === 'picking' && game.inter) {
    return game.inter.pickSequence[game.inter.pickIndex] ?? null;
  }
  return null;
}

function setOneHot(target: number[], offset: number, value: number, size: number): void {
  if (value >= 0 && value < size) target[offset + value] = 1;
}

function buildGlobal(game: GameState, seat: Seat): number[] {
  const feats = new Array<number>(GLOBAL_FEAT_DIM).fill(0);
  const round = game.round;
  const target = Math.max(1, game.target);

  setOneHot(feats, 0, PHASE_INDEX[game.phase] ?? 0, 6);
  const actor = actorSeat(game);
  setOneHot(feats, 6, actor === null ? 0 : actor + 1, 5);

  for (let index = 0; index < 4; index += 1) {
    feats[11 + index] = Math.max(0, Math.min(2, game.scores[index] / target));
  }
  feats[15] = Math.min(1, target / 30);
  feats[16] = Math.min(1, game.roundNumber / 20);

  if (round) {
    for (let index = 0; index < 4; index += 1) {
      const player = round.players[index];
      feats[17 + index] = player.hand.length / 13;
      feats[21 + index] = player.finished ? 1 : 0;
      feats[25 + index] = (player.place ?? 0) / 4;
    }

    const last = round.trick.lastPlay;
    if (last) {
      feats[29] = last.combo.size / 5;
      feats[30] = last.combo.classRank / 8;
      feats[31] = RANK_VALUE[last.combo.rep.rank] / 16;
    }
    feats[32] = round.trick.passes / 4;
    feats[33] = round.firstPlayMade ? 1 : 0;
    feats[34] = round.revealedSolo ? 1 : 0;
    feats[39] = round.finishOrder.length / 4;
    feats[40] = round.players[seat].hand.length / 13;

    let myIdentityCount = round.players[seat].hand.filter(isIdentityCard).length;
    for (const play of round.history) {
      if (play.player === seat) {
        myIdentityCount += play.cards.filter(isIdentityCard).length;
      }
    }
    feats[46] = myIdentityCount >= 2 ? 1 : 0;
  }

  const tributeX = game.lastTribute?.plan.x ?? 0;
  feats[35] = Math.min(1, tributeX / 9);
  feats[36] = Math.min(1, (game.inter?.returnPool.length ?? 0) / 13);
  feats[37] = Math.min(
    1,
    Object.values(game.inter?.pendingReturn ?? {}).reduce((sum, count) => sum + count, 0) / 9,
  );
  feats[38] = Math.min(1, (game.inter?.pickIndex ?? 0) / 9);
  feats[41] = Math.min(1, game.scores[seat] / target);
  setOneHot(feats, 42, seat, 4);
  feats[47] = 0;

  if (feats.length !== GLOBAL_FEAT_DIM) {
    throw new Error(`global feature length ${feats.length} != ${GLOBAL_FEAT_DIM}`);
  }
  return feats;
}

function buildCardFeatures(game: GameState, seat: Seat): number[][] {
  const round = game.round;
  if (!round) {
    return DECK.map(() => new Array<number>(CARD_FEAT_DIM).fill(0));
  }

  const own = new Set(round.players[seat].hand.map((card) => card.id));
  const playedBy = new Map<string, Seat>();
  for (const play of round.history) {
    for (const card of play.cards) playedBy.set(card.id, play.player);
  }
  const trick = new Set((round.trick.lastPlay?.cards ?? []).map((card) => card.id));
  const pool = new Set((game.inter?.returnPool ?? []).map((card) => card.id));
  const tribute = new Set<string>();
  if (game.lastTribute) {
    for (const cards of Object.values(game.lastTribute.given)) {
      for (const card of cards) tribute.add(card.id);
    }
    for (const cards of Object.values(game.lastTribute.received)) {
      for (const card of cards) tribute.add(card.id);
    }
  }

  return DECK.map((card) => {
    const feats = new Array<number>(CARD_FEAT_DIM).fill(0);
    feats[RANKS.indexOf(card.rank)] = 1;
    feats[RANKS.length + SUITS.indexOf(card.suit)] = 1;

    const zoneOffset = RANKS.length + SUITS.length;
    let hasZone = false;
    if (own.has(card.id)) {
      feats[zoneOffset + 0] = 1;
      hasZone = true;
    }
    if (playedBy.has(card.id)) {
      feats[zoneOffset + 1] = 1;
      hasZone = true;
    }
    if (trick.has(card.id)) {
      feats[zoneOffset + 2] = 1;
      hasZone = true;
    }
    if (pool.has(card.id)) {
      feats[zoneOffset + 3] = 1;
      hasZone = true;
    }
    if (tribute.has(card.id)) {
      feats[zoneOffset + 4] = 1;
      hasZone = true;
    }
    if (!hasZone) feats[zoneOffset + 5] = 1;

    const ownerOffset = zoneOffset + 6;
    const owner = own.has(card.id) ? seat : playedBy.get(card.id);
    if (owner === undefined) feats[ownerOffset + 0] = 1;
    else feats[ownerOffset + 1 + owner] = 1;

    feats[28] = isIdentityCard(card) ? 1 : 0;
    feats[29] = isDiamondFour(card) ? 1 : 0;
    feats[30] = card.rank === '2' || card.rank === '3' ? 1 : 0;
    feats[31] = card.rank === 'A' || card.rank === 'K' ? 1 : 0;
    return feats;
  });
}

interface KnownIdentities {
  readonly holders: Map<string, Seat>;
  readonly counts: Map<Seat, number>;
  readonly knownCards: number;
  readonly soloSeat?: Seat;
}

function knownIdentities(round: RoundState): KnownIdentities {
  const holders = new Map<string, Seat>();
  for (let seat = 0; seat < 4; seat += 1) {
    for (const card of round.players[seat].hand) {
      if (isIdentityCard(card)) holders.set(card.id, seat as Seat);
    }
  }
  for (const play of round.history) {
    for (const card of play.cards) {
      if (isIdentityCard(card)) holders.set(card.id, play.player);
    }
  }

  const counts = new Map<Seat, number>();
  for (const holder of holders.values()) {
    counts.set(holder, (counts.get(holder) ?? 0) + 1);
  }
  let soloSeat: Seat | undefined;
  for (const [holder, count] of counts) {
    if (count >= 2) soloSeat = holder;
  }
  return {
    holders,
    counts,
    knownCards: holders.size,
    soloSeat,
  };
}

function relationFor(
  round: RoundState,
  viewerSeat: Seat,
  seat: Seat,
  known: KnownIdentities,
  viewerIdentityCount: number,
): { relation: 'teammate' | 'enemy' | 'unknown'; identity: 'unknown' | 'own' | 'enemy' | 'solo'; isSolo: boolean } {
  const soloSeat = round.revealedSolo ? round.teams.soloSeat : known.soloSeat;
  const isSelf = seat === viewerSeat;
  const isSolo = seat === soloSeat;
  const knownHere = (known.counts.get(seat) ?? 0) > 0;

  if (isSelf) {
    return {
      relation: 'teammate',
      identity: isSolo ? 'solo' : 'own',
      isSolo,
    };
  }

  let relation: 'teammate' | 'enemy' | 'unknown';
  if (soloSeat !== undefined) {
    if (viewerSeat === soloSeat) relation = 'enemy';
    else if (seat === soloSeat) relation = 'enemy';
    else relation = 'teammate';
  } else if (viewerIdentityCount > 0) {
    if (knownHere) relation = 'teammate';
    else if (known.knownCards >= 2) relation = 'enemy';
    else relation = 'unknown';
  } else if (known.knownCards >= 2) {
    relation = knownHere ? 'enemy' : 'teammate';
  } else if (known.knownCards === 1) {
    relation = knownHere ? 'enemy' : 'unknown';
  } else {
    relation = 'unknown';
  }

  const identity = isSolo
    ? 'solo'
    : relation === 'teammate'
    ? 'own'
    : relation === 'enemy'
    ? 'enemy'
    : 'unknown';
  return { relation, identity, isSolo };
}

function buildPlayerFeatures(
  game: GameState,
  viewerSeat: Seat,
  seat: Seat,
): number[] {
  const feats = new Array<number>(PLAYER_FEAT_DIM).fill(0);
  const round = game.round;
  const target = Math.max(1, game.target);
  feats[seat] = 1;
  if (!round) return feats;

  const player = round.players[seat];
  feats[4] = player.hand.length / 13;
  feats[5] = Math.max(0, Math.min(1, game.scores[seat] / target));
  feats[6] = player.finished ? 1 : 0;
  feats[7] = (player.place ?? 0) / 4;
  feats[8] = seat === viewerSeat ? 1 : 0;

  const known = knownIdentities(round);
  const viewerIdentityCount = known.counts.get(viewerSeat) ?? 0;
  const info = relationFor(round, viewerSeat, seat, known, viewerIdentityCount);
  feats[9] = info.relation === 'teammate' ? 1 : 0;
  feats[10] = info.relation === 'enemy' ? 1 : 0;
  feats[11] = info.relation === 'unknown' ? 1 : 0;
  feats[12] = info.isSolo ? 1 : 0;
  feats[13] = round.revealedSolo && info.isSolo ? 1 : 0;
  feats[14] = 0;
  feats[15] = 1; // self-play data: every seat is controlled by an AI
  feats[16] = 1;

  const labels: Record<string, number> = {
    unknown: 17,
    own: 18,
    enemy: 19,
    solo: 20,
  };
  feats[labels[info.identity]] = 1;
  return feats;
}

export function identityTarget(round: RoundState): number[][] {
  const target = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
  const find = (id: string): Seat | null => {
    for (let seat = 0; seat < 4; seat += 1) {
      if (round.players[seat].hand.some((card) => card.id === id)) {
        return seat as Seat;
      }
    }
    for (const play of round.history) {
      if (play.cards.some((card) => card.id === id)) return play.player;
    }
    return null;
  };
  const aceSeat = find('S-A');
  const threeSeat = find('S-3');
  if (aceSeat !== null) target[0][aceSeat] = 1;
  if (threeSeat !== null) target[1][threeSeat] = 1;
  return target;
}

export function sideSeats(round: RoundState, seat: Seat): Seat[] {
  if (round.teams.solo && round.teams.soloSeat !== undefined) {
    if (round.teams.soloSeat === seat) return [seat];
    return ([0, 1, 2, 3] as Seat[]).filter((current) => current !== round.teams.soloSeat);
  }
  const group = round.teams.groups.find((candidate) => candidate.includes(seat));
  return group ? [...group] : [seat];
}

export function buildObservation(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
): BridgeObservation | null {
  const round = game.round;
  if (!round) return null;
  const actions = legalActions(game, seat, phase);
  if (actions.length === 0) return null;

  const cards = buildCardFeatures(game, seat);
  const players = ([0, 1, 2, 3] as Seat[]).map((current) => (
    buildPlayerFeatures(game, seat, current)
  ));

  if (cards.length !== DECK.length || cards.some((row) => row.length !== CARD_FEAT_DIM)) {
    throw new Error('card feature shape mismatch');
  }
  if (players.length !== 4 || players.some((row) => row.length !== PLAYER_FEAT_DIM)) {
    throw new Error('player feature shape mismatch');
  }
  if (actions.some((action) => action.feats.length !== ACTION_FEAT_DIM)) {
    throw new Error('action feature shape mismatch');
  }

  return {
    phase,
    global: buildGlobal(game, seat),
    cards,
    players,
    actions,
  };
}
